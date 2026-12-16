"""Open the ZeFir graphical interface.

In Spyder: open this file and press F5.
Tip: Tools > Preferences > IPython console > Graphics > Backend = "Automatic":
the window then opens without blocking the console, and the variable ``win``
gives access to the results (win.results).
"""
from zefir.gui import launch

win = launch()
