import asyncio
import inspect
import threading

from PyQt5.QtCore import QThread, pyqtSignal

from src.app_logging import get_logger


class WorkerThread(QThread):
    """Background worker for async tasks using a private event loop."""

    response_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    progress = pyqtSignal(object)

    def __init__(self, coro_func, *args, **kwargs):
        super().__init__()
        self.logger = get_logger("ai_agnt.worker")
        self.coro_func = coro_func
        self.args = args
        self.kwargs = kwargs
        self._progress_callback = lambda msg: self.progress.emit(msg)
        self._cancel_event = threading.Event()
        self._loop = None
        self._task = None

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self):
        self._cancel_event.set()
        self.logger.info("Worker cancellation requested")
        if self._loop and self._task and not self._task.done():
            try:
                self._loop.call_soon_threadsafe(self._task.cancel)
            except Exception:
                self.logger.exception("Failed to schedule task cancellation")

    def run(self):
        loop = None
        try:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)

            try:
                sig = inspect.signature(self.coro_func)
                if "progress_callback" in sig.parameters and "progress_callback" not in self.kwargs:
                    self.kwargs["progress_callback"] = self._progress_callback
                if "cancel_checker" in sig.parameters and "cancel_checker" not in self.kwargs:
                    self.kwargs["cancel_checker"] = self.is_cancelled
            except Exception:
                pass

            coro = self.coro_func(*self.args, **self.kwargs)
            self._task = loop.create_task(coro)
            result = loop.run_until_complete(self._task)
            self.response_ready.emit(result)
        except asyncio.CancelledError:
            self.error_occurred.emit("Cancelled")
        except Exception as exc:
            self.logger.exception("Worker execution failed")
            self.error_occurred.emit(str(exc))
        finally:
            if loop is not None:
                loop.close()
            self._task = None
            self._loop = None

