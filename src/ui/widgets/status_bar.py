"""Bottom status bar with five canonical segments.

Order: device | backend state | loaded models | progress message | spinner.
The spinner segment also hosts the in-line Cancel button used during long ops.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QWidget,
)


class AppStatusBar(QStatusBar):
    """Status bar with five permanent segments matching the PRD."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Build the segment layout and seed default text.

        Args:
            parent: Optional Qt parent widget.
        """
        super().__init__(parent)
        self.setSizeGripEnabled(False)

        self._device_label = QLabel("CUDA:0 (unknown)")
        self._device_label.setObjectName("deviceSegment")

        self._state_label = QLabel("Ready")
        self._state_label.setObjectName("stateSegment")

        self._models_label = QLabel("Models: 0")
        self._models_label.setObjectName("modelsSegment")

        self._progress_label = QLabel("")
        self._progress_label.setObjectName("progressSegment")

        # Spinner segment hosts both a progress bar and the cancel button.
        self._spinner_widget = QWidget()
        self._spinner_widget.setObjectName("spinnerSegment")
        spinner_layout = QHBoxLayout(self._spinner_widget)
        spinner_layout.setContentsMargins(0, 0, 0, 0)
        spinner_layout.setSpacing(4)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)  # busy indicator
        self._progress_bar.setMaximumHeight(14)
        self._progress_bar.setFixedWidth(120)
        self._progress_bar.setVisible(False)

        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.setVisible(False)
        self._cancel_button.setEnabled(False)

        spinner_layout.addWidget(self._progress_bar)
        spinner_layout.addWidget(self._cancel_button)

        # Add as permanent widgets in the canonical order.
        for w in (
            self._device_label,
            self._state_label,
            self._models_label,
            self._progress_label,
            self._spinner_widget,
        ):
            self.addPermanentWidget(w)

        self._cancel_handler: Optional[Callable[[], None]] = None
        self._cancel_button.clicked.connect(self._on_cancel)

    def set_device(self, text: str) -> None:
        """Update the device segment, e.g. ``"CUDA:0 (RTX 5080)"``."""
        self._device_label.setText(text)

    def set_backend_state(self, state: str) -> None:
        """Update the backend-state segment label."""
        self._state_label.setText(state)

    def set_models_count(self, count: int) -> None:
        """Update the loaded-models segment label."""
        self._models_label.setText(f"Models: {count}")

    def refresh_models_count(self, models_dir: Path) -> int:
        """Recount ``models/*.pt`` and update the label.

        Args:
            models_dir: Directory containing checkpoint ``.pt`` files.

        Returns:
            The new model count.
        """
        try:
            count = sum(1 for _ in models_dir.glob("*.pt")) if models_dir.exists() else 0
        except OSError:
            count = 0
        self.set_models_count(count)
        return count

    def set_progress_message(self, msg: str) -> None:
        """Update the transient progress-message segment."""
        self._progress_label.setText(msg)

    def set_busy(self, busy: bool, *, allow_cancel: bool = False) -> None:
        """Toggle the spinner / cancel button visibility.

        Args:
            busy: True while a long operation is running.
            allow_cancel: If True the Cancel button is enabled.
        """
        self._progress_bar.setVisible(busy)
        self._cancel_button.setVisible(busy and allow_cancel)
        self._cancel_button.setEnabled(busy and allow_cancel)

    def set_cancel_handler(self, handler: Optional[Callable[[], None]]) -> None:
        """Register the callback fired when Cancel is clicked.

        Args:
            handler: Callable with no args, or ``None`` to detach.
        """
        self._cancel_handler = handler

    def _on_cancel(self) -> None:
        """Internal slot dispatching to the registered cancel handler."""
        if self._cancel_handler is not None:
            self._cancel_handler()

    def permanent_segments(self) -> tuple[QWidget, ...]:
        """Return the segments in their canonical left→right order."""
        return (
            self._device_label,
            self._state_label,
            self._models_label,
            self._progress_label,
            self._spinner_widget,
        )
