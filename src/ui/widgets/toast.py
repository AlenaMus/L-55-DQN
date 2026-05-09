"""Fading non-modal toast for worker error notifications."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QPropertyAnimation, Qt, QTimer
from PyQt6.QtWidgets import QGraphicsOpacityEffect, QLabel, QWidget


class ToastLabel(QLabel):
    """A QLabel overlay that auto-fades after a short delay."""

    def __init__(self, parent: QWidget) -> None:
        """Create the toast hidden, anchored over ``parent``.

        Args:
            parent: The :class:`QMainWindow` (or other widget) to overlay.
        """
        super().__init__("", parent)
        self.setObjectName("toast")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setVisible(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(0.0)
        self.setGraphicsEffect(self._effect)
        self._fade: Optional[QPropertyAnimation] = None
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._begin_fade)

    def show_message(self, msg: str, duration_ms: int = 4000) -> None:
        """Display ``msg`` and start the fade-out timer.

        Args:
            msg: Toast text.
            duration_ms: Total visible duration including fade.
        """
        self.setText(msg)
        self.adjustSize()
        if self.parentWidget() is not None:
            geo = self.parentWidget().rect()
            x = (geo.width() - self.width()) // 2
            y = geo.height() - self.height() - 60
            self.move(x, max(20, y))
        self.setVisible(True)
        self._effect.setOpacity(1.0)
        if self._fade is not None:
            self._fade.stop()
        self._hide_timer.start(max(500, duration_ms - 500))

    def _begin_fade(self) -> None:
        """Animate opacity to zero, then hide the widget."""
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(500)
        self._fade.setStartValue(1.0)
        self._fade.setEndValue(0.0)
        self._fade.finished.connect(lambda: self.setVisible(False))
        self._fade.start()
