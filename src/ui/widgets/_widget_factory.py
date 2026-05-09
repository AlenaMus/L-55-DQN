"""Small widget-builder helpers shared by ``control_bar.py``.

Extracting these keeps ``ControlBar`` itself under the CLAUDE.md §3.1
150-LOC class-file budget while still attaching accessible names and
tooltips to every interactive widget (PRD 3 §2.10 / accessibility).
"""

from __future__ import annotations

from PyQt6.QtCore import QDate
from PyQt6.QtGui import QRegularExpressionValidator
from PyQt6.QtWidgets import QComboBox, QDateEdit, QLineEdit, QPushButton


def make_combo(name: str, tip: str) -> QComboBox:
    """Build a non-editable QComboBox with accessible name and tooltip."""
    w = QComboBox()
    w.setEditable(False)
    w.setAccessibleName(name)
    w.setToolTip(tip)
    return w


def make_line_edit(
    name: str,
    placeholder: str,
    validator: QRegularExpressionValidator,
    tip: str,
) -> QLineEdit:
    """Build a QLineEdit with placeholder, validator, accessible name, tooltip."""
    w = QLineEdit()
    w.setPlaceholderText(placeholder)
    w.setValidator(validator)
    w.setAccessibleName(name)
    w.setToolTip(tip)
    return w


def make_date_edit(name: str, value: QDate, max_date: QDate) -> QDateEdit:
    """Build a QDateEdit with calendar popup, ISO format, and accessible name."""
    w = QDateEdit()
    w.setCalendarPopup(True)
    w.setDisplayFormat("yyyy-MM-dd")
    w.setAccessibleName(name)
    w.setDate(value)
    w.setMaximumDate(max_date)
    return w


def make_button(text: str, tip: str) -> QPushButton:
    """Build a QPushButton with text, tooltip, and matching accessible name."""
    w = QPushButton(text)
    w.setToolTip(tip)
    w.setAccessibleName(f"{text} button")
    return w
