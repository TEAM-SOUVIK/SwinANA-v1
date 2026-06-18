from PySide6.QtWidgets import QSplashScreen
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt


class SplashScreen(QSplashScreen):

    def __init__(self, image_path):

        pixmap = QPixmap(image_path)

        super().__init__(
            pixmap,
            Qt.WindowStaysOnTopHint
        )

        self.showMessage(
            "Initializing SwinANA AI Engine...",
            Qt.AlignBottom | Qt.AlignCenter,
            Qt.white
        )