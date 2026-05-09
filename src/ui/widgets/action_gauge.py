"""Predicted-action gauge — large label + confidence progress bar."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

_DEFAULT_ACTION = "WAITING"


class ActionGauge(QFrame):
    """QFrame showing 'Predicted Action' + label + confidence bar."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Build the gauge in its default WAITING/0% state."""
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.Shape.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        title = QLabel("Predicted Action")
        title.setObjectName("cardTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        self._action_label = QLabel(_DEFAULT_ACTION)
        self._action_label.setObjectName("actionLabel")
        self._action_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._action_label.setProperty("action", _DEFAULT_ACTION)
        layout.addWidget(self._action_label)

        confidence_row = QHBoxLayout()
        conf_label = QLabel("Confidence:")
        confidence_row.addWidget(conf_label)
        self._confidence_bar = QProgressBar()
        self._confidence_bar.setRange(0, 100)
        self._confidence_bar.setValue(0)
        self._confidence_bar.setFormat("%p%")
        self._confidence_bar.setToolTip("Vscore (0–100): max-Q normalized confidence.")
        confidence_row.addWidget(self._confidence_bar, stretch=1)
        layout.addLayout(confidence_row)

    def set_action(self, action: str) -> None:
        """Update the action label text and color via QSS property.

        Args:
            action: One of ``BUY``, ``SELL``, ``HOLD``, ``WAITING``.
        """
        upper = action.upper()
        if upper not in {"BUY", "SELL", "HOLD", "WAITING"}:
            upper = "WAITING"
        self._action_label.setText(upper)
        self._action_label.setProperty("action", upper)
        # Force QSS re-evaluation for the property selector.
        self._action_label.style().unpolish(self._action_label)
        self._action_label.style().polish(self._action_label)

    def set_vscore(self, value: float) -> None:
        """Set the confidence bar to a clamped 0..100 integer.

        Args:
            value: Vscore in [0, 100]; clamped if outside.
        """
        clamped = max(0, min(100, int(round(float(value)))))
        self._confidence_bar.setValue(clamped)

    def reset(self) -> None:
        """Restore the gauge to its WAITING / 0% default state."""
        self.set_action(_DEFAULT_ACTION)
        self.set_vscore(0)

    def action_text(self) -> str:
        """Return the current action label text (for tests)."""
        return self._action_label.text()

    def vscore_value(self) -> int:
        """Return the current confidence bar value (for tests)."""
        return self._confidence_bar.value()
