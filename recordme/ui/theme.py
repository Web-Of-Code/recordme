"""Dark Qt stylesheet."""

BG = "#16181d"
PANEL = "#1f2229"
EDGE = "#2c313a"
TEXT = "#d8dce4"
DIM = "#8b93a1"
ACCENT = "#4aa3ff"
REC = "#e5484d"
OK = "#46c37b"
WARN = "#e5b94a"

STYLE = f"""
* {{ color: {TEXT}; font-size: 13px; }}
QWidget {{ background: {BG}; }}
QGroupBox {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 6px;
            margin-top: 14px; padding: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {DIM}; background: transparent; }}
QLabel {{ background: transparent; }}
QPushButton {{ background: {EDGE}; border: 1px solid #3a404c; border-radius: 4px; padding: 5px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #5a606c; background: {PANEL}; }}
QPushButton#rec {{ background: {REC}; border-color: {REC}; font-weight: bold; }}
QPushButton#rec:disabled {{ background: #4a2a2d; color: #8a6a6c; }}
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background: {BG}; border: 1px solid {EDGE}; border-radius: 4px; padding: 3px 6px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {ACCENT}; }}
QTableWidget {{ background: {BG}; gridline-color: {EDGE}; border: 1px solid {EDGE};
               selection-background-color: #26405c; }}
QHeaderView::section {{ background: {PANEL}; border: none; border-bottom: 1px solid {EDGE};
                       padding: 4px; color: {DIM}; }}
QStatusBar {{ background: {PANEL}; color: {DIM}; }}
QCheckBox {{ background: transparent; }}
"""
