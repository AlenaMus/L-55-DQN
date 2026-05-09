"""Plain-text reasoning panel consumed verbatim from the SDK."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

_PLACEHOLDER = "Explanation will appear here."


class ReasoningPanel(QFrame):
    """QFrame with a header + word-wrapped reasoning label."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Construct the panel with the default placeholder text."""
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.Shape.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)

        header = QLabel("Reasoning:")
        header.setObjectName("cardTitle")
        layout.addWidget(header)

        self._body = QLabel(_PLACEHOLDER)
        self._body.setWordWrap(True)
        self._body.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._body, stretch=1)

    def set_text(self, text: str) -> None:
        """Replace the reasoning text with the SDK-provided string.

        Args:
            text: Reasoning string consumed verbatim from ``Prediction``.
        """
        self._body.setText(text or _PLACEHOLDER)

    def reset(self) -> None:
        """Restore the placeholder text on ticker / date change."""
        self._body.setText(_PLACEHOLDER)

    def text(self) -> str:
        """Return the current body text (for tests)."""
        return self._body.text()
