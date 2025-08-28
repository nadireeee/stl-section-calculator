# workers/process_model_loader_worker.py
from PyQt5.QtCore import QThread, pyqtSignal
from multiprocessing import Process, Pipe
import numpy as np
import os
import tempfile
import traceback


def _resolve_tmp_dir() -> str:
    """
    Geçici klasörü belirler.
    - Öncelik: PROJECT_TMP_DIR ortam değişkeni
    - Aksi halde: sistemin geçici klasörü (tempfile.gettempdir)
    """
    tmp = os.environ.get("PROJECT_TMP_DIR")
    if tmp:
        return tmp
    return tempfile.gettempdir()


def _child_load(file_path: str, conn):
    """
    Ayrı bir süreçte modeli yükler, V/F/C/S dizilerini sıkıştırılmış .npz
    dosyasına yazar ve dosya yolunu üst sürece gönderir.
    """
    try:
        from adapters.model_loader import ModelLoader

        loader = ModelLoader()
        ok = loader.load_model(file_path)
        if not ok:
            conn.send({"ok": False, "err": f"Model could not be loaded: {file_path}"})
            return

        # Normalleştirilmiş veriler
        V = loader.get_vertices()
        F = loader.get_faces()
        C = loader.center
        S = loader.scale

        # Esnek geçici klasör: D:\ gibi sabit disklere bağlı değil
        TMP_DIR = _resolve_tmp_dir()
        os.makedirs(TMP_DIR, exist_ok=True)

        # Geçici NPZ dosyası
        tmp = tempfile.NamedTemporaryFile(
            prefix="mesh_", suffix=".npz", dir=TMP_DIR, delete=False
        )
        tmp_path = tmp.name
        tmp.close()

        np.savez_compressed(tmp_path, V=V, F=F, C=C, S=S)

        conn.send({"ok": True, "path": tmp_path})

    except Exception as e:
        conn.send({"ok": False, "err": f"{e}\n{traceback.format_exc()}"})
    finally:
        try:
            conn.close()
        except Exception:
            pass


class ProcessModelLoaderWorker(QThread):
    """
    Modeli ayrı bir süreçte yükler; tamamlandığında (V, F, C, S) sinyali yollar.
    Hata durumunda 'error' sinyali yayar.
    """
    loaded = pyqtSignal(object, object, object, object)  # (V, F, C, S)
    error = pyqtSignal(str)

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path
        self._proc = None
        self._parent_conn = None

    def cancel(self):
        """UI kapanırken ya da kullanıcı iptal ettiğinde çağrılır."""
        try:
            self.requestInterruption()
        except Exception:
            pass
        try:
            if self._parent_conn is not None:
                # run() içindeki poll/recv döngüsünü kırar
                self._parent_conn.close()
        except Exception:
            pass
        try:
            if self._proc is not None and self._proc.is_alive():
                self._proc.terminate()
        except Exception:
            pass

    def run(self):
        parent_conn, child_conn = Pipe(duplex=False)
        self._parent_conn = parent_conn

        self._proc = Process(target=_child_load, args=(self.file_path, child_conn))
        self._proc.daemon = True
        self._proc.start()

        msg = None
        try:
            # Kısa aralıklarla kontrol: iptal istenmişse çık
            while True:
                if self.isInterruptionRequested():
                    break
                if parent_conn.poll(0.05):
                    msg = parent_conn.recv()
                    break
        except EOFError:
            msg = {"ok": False, "err": "Communication lost (EOF)."}
        except Exception as e:
            msg = {"ok": False, "err": f"{e}\n{traceback.format_exc()}"}
        finally:
            try:
                parent_conn.close()
            except Exception:
                pass
            try:
                if self._proc is not None:
                    self._proc.join(timeout=0.1)
            except Exception:
                pass

        # İptal edildiyse sinyal göndermeden sessizce çık
        if msg is None:
            return

        if not msg.get("ok"):
            self.error.emit(msg.get("err") or "Unknown error")
            return

        path = msg["path"]
        try:
            with np.load(path) as data:
                V = data["V"]
                F = data["F"]
                C = data["C"]
                S = float(data["S"])
        finally:
            try:
                os.remove(path)
            except Exception:
                pass

        self.loaded.emit(V, F, C, S)
