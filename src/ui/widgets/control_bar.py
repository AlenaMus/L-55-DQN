"""Top control bar: ticker selector + date pickers + four action buttons.

Layout (left → right): ``[QComboBox, QLineEdit, QDateEdit, QDateEdit,
QPushButton x4]``. ``effective_ticker()`` returns the custom field when
non-empty, else the dropdown selection.
"""

from __future__ import annotations

from typing import Iterable, TypedDict

from PyQt6.QtCore import QDate, QRegularExpression, pyqtSignal
from PyQt6.QtGui import QRegularExpressionValidator
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget

from src.ui.widgets._widget_factory import (
    make_button,
    make_combo,
    make_date_edit,
    make_line_edit,
)


class ButtonStates(TypedDict):
    """Enabled flags for the four sequential buttons."""

    prepare: bool
    train: bool
    backtest: bool
    predict: bool


class ControlBar(QWidget):
    """Single horizontal row matching screenshot 1."""

    prepare_clicked = pyqtSignal()
    train_clicked = pyqtSignal()
    backtest_clicked = pyqtSignal()
    predict_clicked = pyqtSignal()
    ticker_changed = pyqtSignal(str)
    date_changed = pyqtSignal(str, str)

    def __init__(self, known_tickers: Iterable[str] = (), parent: QWidget | None = None) -> None:
        """Build the control bar.

        Args:
            known_tickers: Initial dropdown contents.
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self._last_ticker: str = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(6)

        today = QDate.currentDate()
        layout.addWidget(QLabel("Ticker:"))
        self.ticker_dropdown = make_combo("Ticker dropdown", "Suggested tickers from config")
        self.set_known_tickers(known_tickers)
        layout.addWidget(self.ticker_dropdown)
        re = QRegularExpression(r"[A-Za-z][A-Za-z0-9.\-]{0,9}")
        self.custom_ticker = make_line_edit(
            "Custom ticker symbol", "or type symbol",
            QRegularExpressionValidator(re), "When non-empty, overrides the dropdown",
        )
        layout.addWidget(self.custom_ticker)
        layout.addWidget(QLabel("Start:"))
        self.start_date = make_date_edit("Start date", today.addYears(-10), today)
        layout.addWidget(self.start_date)
        layout.addWidget(QLabel("End:"))
        self.end_date = make_date_edit("End date", today, today)
        layout.addWidget(self.end_date)
        self.prepare_button = make_button("Prepare Data", "Fetch OHLCV and build (N, 30, 10) windows")
        self.train_button = make_button("Train Model", "Train Dueling DQN; reuses cached checkpoints")
        self.backtest_button = make_button("Run Backtest", "Replay policy on held-out 20% test split")
        self.predict_button = make_button("Predict Next", "BUY/SELL/HOLD + 20-bar future overlay")
        for btn in (self.prepare_button, self.train_button, self.backtest_button, self.predict_button):
            layout.addWidget(btn)
        layout.addStretch(1)

        self.set_button_states({"prepare": True, "train": False, "backtest": False, "predict": False})

        # Wire signals
        self.prepare_button.clicked.connect(self.prepare_clicked.emit)
        self.train_button.clicked.connect(self.train_clicked.emit)
        self.backtest_button.clicked.connect(self.backtest_clicked.emit)
        self.predict_button.clicked.connect(self.predict_clicked.emit)
        self.ticker_dropdown.currentIndexChanged.connect(self._emit_ticker_change)
        self.custom_ticker.textChanged.connect(self._on_custom_ticker_change)
        self.start_date.dateChanged.connect(self._emit_dates)
        self.end_date.dateChanged.connect(self._emit_dates)
        self._refresh_validity()

    def set_known_tickers(self, tickers: Iterable[str]) -> None:
        """Replace the dropdown contents with the supplied tickers."""
        self.ticker_dropdown.blockSignals(True)
        self.ticker_dropdown.clear()
        self.ticker_dropdown.addItems(list(tickers))
        self.ticker_dropdown.blockSignals(False)
        if self.ticker_dropdown.count() > 0:
            self.ticker_dropdown.setCurrentIndex(0)

    def effective_ticker(self) -> str:
        """Return the active ticker (custom field wins over dropdown)."""
        custom = self.custom_ticker.text().strip().upper()
        if custom:
            return custom
        return self.ticker_dropdown.currentText().strip().upper()

    def date_range(self) -> tuple[str, str]:
        """Return (start, end) as ISO yyyy-MM-dd strings."""
        return (
            self.start_date.date().toString("yyyy-MM-dd"),
            self.end_date.date().toString("yyyy-MM-dd"),
        )

    def set_button_states(self, states: ButtonStates) -> None:
        """Apply enable flags to the four buttons in one call."""
        self.prepare_button.setEnabled(bool(states["prepare"]))
        self.train_button.setEnabled(bool(states["train"]))
        self.backtest_button.setEnabled(bool(states["backtest"]))
        self.predict_button.setEnabled(bool(states["predict"]))

    def is_valid(self) -> bool:
        """Return True iff ticker is non-empty and end >= start."""
        return bool(self.effective_ticker()) and self.end_date.date() >= self.start_date.date()

    def _emit_ticker_change(self) -> None:
        """Re-emit ``ticker_changed`` if the effective ticker actually changed."""
        new = self.effective_ticker()
        if new != self._last_ticker:
            self._last_ticker = new
            self.ticker_changed.emit(new)
        self._refresh_validity()

    def _on_custom_ticker_change(self, text: str) -> None:
        """Track changes to the custom ticker field."""
        upper = text.upper()
        if upper != text:
            self.custom_ticker.blockSignals(True)
            self.custom_ticker.setText(upper)
            self.custom_ticker.blockSignals(False)
        self._emit_ticker_change()

    def _emit_dates(self) -> None:
        """Re-emit ``date_changed`` and refresh validation borders."""
        s, e = self.date_range()
        self.date_changed.emit(s, e)
        self._refresh_validity()

    def _refresh_validity(self) -> None:
        """Update inline red-border markers on invalid inputs."""
        ticker_ok = bool(self.effective_ticker())
        self.custom_ticker.setProperty("invalid", not ticker_ok)
        self.custom_ticker.setToolTip("" if ticker_ok else "Enter a symbol")
        end_ok = self.end_date.date() >= self.start_date.date()
        self.end_date.setProperty("invalid", not end_ok)
        self.end_date.setToolTip("" if end_ok else "End must be after start")
        for w in (self.custom_ticker, self.end_date):
            w.style().unpolish(w)
            w.style().polish(w)
