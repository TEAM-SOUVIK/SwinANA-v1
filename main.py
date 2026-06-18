import sys
import time
import traceback

from PySide6.QtWidgets import (
    QApplication,
    QMessageBox
)

from PySide6.QtGui import QIcon

from ui.main_window import MainWindow
from ui.splash_screen import SplashScreen

from utils.resource_path import (
    resource_path
)


def main():

    app = QApplication(sys.argv)

    app.setApplicationName(
        "SwinANA"
    )

    app.setApplicationVersion(
        "1.0"
    )

    icon_path = resource_path(
        "assets/app_icon.ico"
    )

    app.setWindowIcon(
        QIcon(icon_path)
    )

    splash = SplashScreen(
        resource_path(
            "assets/splash.png"
        )
    )

    splash.show()

    app.processEvents()

    start_time = time.time()

    try:

        window = MainWindow()

    except Exception as e:

        traceback.print_exc()

        QMessageBox.critical(
            None,
            "Startup Error",
            str(e)
        )

        sys.exit(1)

    elapsed = time.time() - start_time

    remaining = max(
        0,
        4 - elapsed
    )

    time.sleep(remaining)

    window.show()

    window.statusBar().showMessage(
        "🟢 SwinANA Ready"
    )

    splash.finish(window)

    sys.exit(
        app.exec()
    )


if __name__ == "__main__":
    main()