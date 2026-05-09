"""Candlestick chart with optional 20-bar future-price overlay.

Backed by ``pyqtgraph``. ``set_data(df)`` redraws the bars; the future
overlay is added via ``set_future_overlay(...)`` and is automatically
cleared on the next ``set_data`` call (covers ticker / date changes).
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen, QPicture
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.ui.styles.colors import BG_BLACK, CANDLE_GREEN, CANDLE_RED, FUTURE_OVERLAY


class CandleItem(pg.GraphicsObject):
    """Custom pyqtgraph item that renders an OHLC bar series."""

    def __init__(self, ohlc: Sequence[tuple[float, float, float, float, float]]) -> None:
        """Pre-paint the candles into a :class:`QPicture` for fast redraw.

        Args:
            ohlc: Iterable of ``(x, open, high, low, close)`` tuples.
        """
        super().__init__()
        self._picture = QPicture()
        self._build(ohlc)

    def _build(self, ohlc: Sequence[tuple[float, float, float, float, float]]) -> None:
        """Render every candle into the cached :class:`QPicture`."""
        painter = QPainter(self._picture)
        try:
            width = 0.6
            for x, o, h, low, c in ohlc:
                color = CANDLE_GREEN if c >= o else CANDLE_RED
                pen = QPen(QColor(color))
                pen.setWidthF(1.0)
                painter.setPen(pen)
                painter.drawLine(QPointF(x, low), QPointF(x, h))
                painter.setBrush(QBrush(QColor(color)))
                painter.drawRect(QRectF(x - width / 2, min(o, c), width, abs(c - o) or 1e-9))
        finally:
            painter.end()

    def paint(self, painter: QPainter, *_: object) -> None:  # noqa: D401
        """Paint the cached picture onto the canvas."""
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self) -> QRectF:  # noqa: D401
        """Return the cached picture's bounding rect."""
        return QRectF(self._picture.boundingRect())


class CandlestickChart(QWidget):
    """Composite widget exposing a chart and the cyan dashed overlay."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Construct the empty chart and the overlay caption."""
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._plot = pg.PlotWidget(background=BG_BLACK)
        self._plot.showGrid(x=True, y=True, alpha=0.2)
        self._plot.getPlotItem().getViewBox().setMouseEnabled(x=True, y=True)
        layout.addWidget(self._plot, stretch=1)

        self._caption = QLabel("Model belief — not a forecast.")
        self._caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._caption.setStyleSheet("color: #B0B0B0; font-size: 11px;")
        self._caption.setVisible(False)
        layout.addWidget(self._caption)

        self._candle_item: Optional[CandleItem] = None
        self._overlay_items: list[pg.GraphicsObject] = []
        self._last_x: Optional[float] = None
        self._last_close: Optional[float] = None

    def clear(self) -> None:
        """Remove all candle and overlay items from the plot."""
        self._plot.clear()
        self._candle_item = None
        self._overlay_items.clear()
        self._caption.setVisible(False)

    def set_data(self, df: Optional[pd.DataFrame]) -> None:
        """Replace the candles with the OHLC rows of ``df``.

        Args:
            df: DataFrame with columns ``Open, High, Low, Close`` indexed by
                date. Pass ``None`` to render an empty plot.
        """
        self.clear()
        if df is None or len(df) == 0:
            return
        ohlc: list[tuple[float, float, float, float, float]] = []
        for i, row in enumerate(df.itertuples(index=False)):
            o = float(getattr(row, "Open"))
            h = float(getattr(row, "High"))
            low = float(getattr(row, "Low"))
            c = float(getattr(row, "Close"))
            ohlc.append((float(i), o, h, low, c))
        if ohlc:
            self._candle_item = CandleItem(ohlc)
            self._plot.addItem(self._candle_item)
            self._last_x = ohlc[-1][0]
            self._last_close = ohlc[-1][4]
            self._plot.enableAutoRange("xy", True)

    def set_future_overlay(
        self,
        future_prices: Iterable[float],
        action_sequence: Optional[Sequence[Any]] = None,
    ) -> None:
        """Draw a cyan dashed projection of future closes.

        Args:
            future_prices: Iterable of N future close prices.
            action_sequence: Optional iterable of actions per future bar.
                Elements may be strings (``"BUY"`` / ``"SELL"`` / ``"HOLD"``)
                or integer action ids. Transition points (where the value
                differs from the prior bar) are decorated with a marker.
        """
        prices = [float(p) for p in future_prices]
        if not prices or self._last_x is None or self._last_close is None:
            return
        for item in self._overlay_items:
            self._plot.removeItem(item)
        self._overlay_items.clear()

        xs = [self._last_x] + [self._last_x + i + 1 for i in range(len(prices))]
        ys = [self._last_close] + prices
        pen = pg.mkPen(color=FUTURE_OVERLAY, width=2, style=Qt.PenStyle.DashLine)
        line = self._plot.plot(xs, ys, pen=pen)
        self._overlay_items.append(line)

        if action_sequence is not None:
            actions = list(action_sequence)
            transitions: list[tuple[float, float]] = []
            prev: Any = None
            for idx, action in enumerate(actions):
                if prev is not None and action != prev and idx < len(prices):
                    transitions.append((self._last_x + idx + 1, prices[idx]))
                prev = action
            if transitions:
                xs2 = [t[0] for t in transitions]
                ys2 = [t[1] for t in transitions]
                marker = self._plot.plot(
                    xs2,
                    ys2,
                    pen=None,
                    symbol="o",
                    symbolBrush=FUTURE_OVERLAY,
                    symbolSize=8,
                )
                self._overlay_items.append(marker)
        self._caption.setVisible(True)

    def overlay_item_count(self) -> int:
        """Return the count of overlay items currently on the plot."""
        return len(self._overlay_items)
