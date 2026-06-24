import os

from PySide6.QtCore import Qt, QSize, QTimer
from PySide6.QtGui import QPixmap, QIcon
from backend.report_generator import ReportGenerator
from utils.resource_path import resource_path



from PySide6.QtWidgets import (
    QMainWindow,
    QMenuBar,
    QWidget,
    QMessageBox,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QLabel,
    QGroupBox,
    QTabWidget,
    QTextEdit,
    QSplitter,
    QFileDialog,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem
)

from backend.sample_manager import SampleManager
from backend.predictor import Predictor

from PIL import Image

import tempfile

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "SwinANA - Automated ANA Pattern Analysis System"
        )
        self.resize(1600, 900)

        self.manager = SampleManager()

        self.predictor = Predictor(
            resource_path(
                "models/best_val_swinana_fam.pt"
            )
        )
        self.report_generator = ReportGenerator()

        self.latest_report_data = None

        self.report_history = []
        self.analysis_results = []

        self.current_sample_id = None

        self.setup_ui()

        self.load_logo()

        self.connect_signals()

        self.create_menu()

        self.statusBar().showMessage(
            "Ready"
        )

    def setup_ui(self):

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_container = QVBoxLayout(
            central_widget
        )

        header_widget = QWidget()

        header_layout = QHBoxLayout(
            header_widget
        )

        header_widget.setMaximumHeight(
            90
        )

        header_widget.setMinimumHeight(
            90
        )

        self.logo_label = QLabel()

        self.logo_label.setFixedSize(
            80,
            80
        )

        self.logo_label.setAlignment(
            Qt.AlignCenter
        )

        title_layout = QVBoxLayout()

        title_layout.setSpacing(2)
        title_layout.setContentsMargins(
            0,
            0,
            0,
            0
        )

        self.main_title = QLabel(
            "SwinANA"
        )

        self.main_title.setStyleSheet(
            """
            font-size:24px;
            font-weight:bold;
            color:#0D47A1;
            """
        )

        self.sub_title = QLabel(
            "Automated ANA Pattern Analysis System"
        )

        self.sub_title.setStyleSheet(
            """
            font-size:11px;
            color:#AAAAAA;
            """
        )

        title_layout.addWidget(
            self.main_title
        )

        title_layout.addWidget(
            self.sub_title
        )

        header_layout.addWidget(
            self.logo_label
        )

        header_layout.addLayout(
            title_layout
        )

        header_layout.addStretch()
        header_layout.setContentsMargins(
            10,
            5,
            10,
            5
        )
        main_container.addWidget(
            header_widget
        )

        main_layout = QHBoxLayout()

        main_container.addLayout(
            main_layout
        )

        splitter = QSplitter(Qt.Horizontal)

        # ==================================================
        # LEFT PANEL
        # ==================================================

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        left_title = QLabel("Instances")
        left_title.setStyleSheet(
            "font-size:18px;font-weight:bold;"
        )

        self.instance_list = QListWidget()

        self.btn_add_instance = QPushButton(
            "Add Instance"
        )

        self.btn_delete_instance = QPushButton(
            "Delete Instance"
        )

        self.btn_new_session = QPushButton(
            "New Session"
        )

        left_layout.addWidget(left_title)
        left_layout.addWidget(self.instance_list)

        left_layout.addWidget(
            self.btn_add_instance
        )

        left_layout.addWidget(
            self.btn_delete_instance
        )

        left_layout.addWidget(
            self.btn_new_session
        )

        # ==================================================
        # CENTER PANEL
        # ==================================================

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)

        image_box = QGroupBox("Instance Images")

        image_box_layout = QVBoxLayout(image_box)

        self.image_list = QListWidget()

        self.image_list.setViewMode(
            QListWidget.IconMode
        )

        self.image_list.setIconSize(
            QSize(150, 150)
        )

        self.image_list.setResizeMode(
            QListWidget.Adjust
        )

        self.image_list.setSpacing(10)

        self.btn_add_images = QPushButton(
            "Add Images"
        )

        self.btn_analyze = QPushButton(
            "Analyze Sample"
        )

        self.btn_pdf = QPushButton(
            "Generate PDF Report"
        )

        image_box_layout.addWidget(
            self.image_list
        )

        image_box_layout.addWidget(
            self.btn_add_images
        )

        image_box_layout.addWidget(
            self.btn_analyze
        )

        image_box_layout.addWidget(
            self.btn_pdf
        )

        center_layout.addWidget(image_box)

        # ==================================================
        # RIGHT PANEL
        # ==================================================

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        result_box = QGroupBox("Prediction")

        result_layout = QVBoxLayout(result_box)

        self.lbl_prediction = QLabel(
            "Prediction: -"
        )

        self.lbl_confidence = QLabel(
            "Confidence: -"
        )

        self.lbl_images = QLabel(
            "Images Used: -"
        )

        self.lbl_dominant = QLabel(
            "Dominant Source: -"
        )

        self.lbl_alpha = QLabel(
            "DenseNet Attention: -"
        )

        self.lbl_beta = QLabel(
            "Swin Attention: -"
        )

        result_layout.addWidget(
            self.lbl_alpha
        )

        result_layout.addWidget(
            self.lbl_beta
        )

        result_layout.addWidget(
            self.lbl_dominant
        )

        result_layout.addWidget(
            self.lbl_prediction
        )

        result_layout.addWidget(
            self.lbl_confidence
        )

        result_layout.addWidget(
            self.lbl_images
        )

        right_layout.addWidget(result_box)

        # ==================================================
        # PROBABILITY BOX
        # ==================================================

        prob_box = QGroupBox(
            "Probability Distribution"
        )

        prob_layout = QVBoxLayout(prob_box)

        self.prob_text = QTextEdit()
        self.prob_text.setReadOnly(True)
        self.prob_text.setFixedHeight(130)

        prob_layout.addWidget(
            self.prob_text
        )

        right_layout.addWidget(prob_box)

        # ==================================================
        # PROGRESS BAR
        # ==================================================

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)

        right_layout.addWidget(
            self.progress_bar
        )

        self.results_table = QTableWidget()
        self.results_table.setFixedHeight(120)
        self.results_table.horizontalHeader().setStretchLastSection(
            True
        )

        self.results_table.setColumnCount(3)
        self.results_table.setColumnWidth(
            0,
            120
        )

        self.results_table.setColumnWidth(
            1,
            250
        )

        self.results_table.horizontalHeader(
        ).setStretchLastSection(True)
        self.results_table.setHorizontalHeaderLabels(
            [
                "Instance",
                "Prediction",
                "Confidence"
            ]
        )

        right_layout.addWidget(
            self.results_table
        )
        # ==================================================
        # VISUALIZATION TABS
        # ==================================================

        self.tabs = QTabWidget()

        self.tabs.setMinimumHeight(300)

        # ======================
        # ORIGINAL TAB
        # ======================

        self.original_tab = QLabel()
        self.original_tab.setAlignment(
            Qt.AlignCenter
        )

        # ======================
        # CLAHE TAB
        # ======================

        self.clahe_tab = QLabel()
        self.clahe_tab.setAlignment(
            Qt.AlignCenter
        )

        # ======================
        # CAM ANALYSIS TAB
        # ======================

        self.cam_analysis_widget = QWidget()

        cam_layout = QGridLayout(
            self.cam_analysis_widget
        )

        cam_layout.setContentsMargins(5, 5, 5, 5)
        cam_layout.setSpacing(5)

        self.swin_title = QLabel(
            "Swin Transformer Attention"
        )

        self.swin_title.setAlignment(
            Qt.AlignCenter
        )

        self.swin_title.setStyleSheet(
            "font-weight:bold;"
        )

        self.cnn_title = QLabel(
            "DenseNet Texture Attention"
        )

        self.cnn_title.setAlignment(
            Qt.AlignCenter
        )

        self.cnn_title.setStyleSheet(
            "font-weight:bold;"
        )

        self.swin_overlay_label = QLabel()

        self.cnn_overlay_label = QLabel()

        self.swin_overlay_label.setToolTip(
            "Swin Overlay"
        )
        self.cnn_overlay_label.setToolTip(
            "DenseNet Overlay"
        )

        for label in [
            self.swin_overlay_label,
            self.cnn_overlay_label
        ]:
            label.setMinimumSize(300, 220)
            label.setAlignment(Qt.AlignCenter)

        cam_layout.addWidget(
            self.swin_title,
            0,
            0
        )

        cam_layout.addWidget(
            self.cnn_title,
            0,
            1
        )

        cam_layout.addWidget(
            self.swin_overlay_label,
            1,
            0
        )

        cam_layout.addWidget(
            self.cnn_overlay_label,
            1,
            1
        )
        cam_layout.setContentsMargins(10, 10, 10, 10)
        cam_layout.setHorizontalSpacing(40)
        cam_layout.setVerticalSpacing(5)
        self.original_tab.setAlignment(
            Qt.AlignCenter
        )

        self.clahe_tab.setAlignment(
            Qt.AlignCenter
        )

        self.tabs.addTab(
            self.original_tab,
            "Original"
        )

        self.tabs.addTab(
            self.clahe_tab,
            "CLAHE"
        )

        self.tabs.addTab(
            self.cam_analysis_widget,
            "CAM Analysis"
        )

        right_layout.addWidget(
            self.tabs
        )
        self.btn_save_image = QPushButton(
            "Save Current Image"
        )

        right_layout.addWidget(
            self.btn_save_image
        )
        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)

        splitter.setSizes(
            [250, 500, 800]
        )

        main_layout.addWidget(splitter)
        self.resize(1600, 900)
        self.setMinimumSize(1200, 800)
        self.apply_light_theme()

    def create_menu(self):

        menu_bar = self.menuBar()

        help_menu = menu_bar.addMenu(
            "Help"
        )

        about_action = help_menu.addAction(
            "About SwinANA"
        )

        about_action.triggered.connect(
            self.show_about_dialog
        )

    def show_about_dialog(self):

        QMessageBox.about(
            self,
            "About SwinANA",
            """
            <h2>SwinANA v1.0</h2>

            <p>
            Automated ANA Pattern Analysis System
            </p>

            <hr>

            <b>Architecture</b><br>
            • DenseNet121 Branch<br>
            • Swin Transformer Branch<br>
            • Fluorescence Attention Module (FAM)<br>
            • CLAHE Enhancement<br>
            • EigenCAM Visualization<br>

            <br>

            <b>Developed By</b><br>
            Dr. Oishila Bandyopadhyay<br>
            Mr. Souvik Das<br>
            Indian Institute of Information Technology Kalyani

            <br><br>

            <b>Funding</b><br>
            Self Funded

            <br><br>

            Version: 1.0
            """
        )


    def display_numpy_image(
            self,
            array,
            label_widget
    ):

        try:

            temp_file = tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False
            )

            temp_file.close()

            Image.fromarray(
                array
            ).save(
                temp_file.name
            )

            pixmap = QPixmap(
                temp_file.name
            )

            if pixmap.isNull():
                return

            pixmap = pixmap.scaled(
                250,
                180,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )

            label_widget.setPixmap(
                pixmap
            )

        except Exception as e:

            print(
                "Display Image Error:",
                e
            )

    def connect_signals(self):

        self.btn_add_instance.clicked.connect(
            self.add_sample
        )
        self.btn_save_image.clicked.connect(
            self.save_current_image
        )
        self.btn_pdf.clicked.connect(
            self.generate_pdf_report
        )

        self.btn_delete_instance.clicked.connect(
            self.delete_sample
        )

        self.btn_add_images.clicked.connect(
            self.add_images
        )

        self.btn_new_session.clicked.connect(
            self.new_session
        )

        self.instance_list.currentRowChanged.connect(
            self.sample_selected
        )

        self.btn_analyze.clicked.connect(
            self.analyze_sample
        )

    def add_sample(self):

        sample_id = self.manager.add_sample()

        if sample_id is None:
            return

        sample = self.manager.samples[sample_id]

        self.instance_list.addItem(
            sample["name"]
        )

    def delete_sample(self):

        row = self.instance_list.currentRow()

        if row < 0:
            return

        sample_ids = list(
            self.manager.samples.keys()
        )

        sample_id = sample_ids[row]

        self.manager.delete_sample(
            sample_id
        )

        self.instance_list.takeItem(row)

        self.image_list.clear()

    def sample_selected(self, row):

        if row < 0:
            return

        sample_ids = list(
            self.manager.samples.keys()
        )

        self.current_sample_id = sample_ids[row]

        self.refresh_images()

    def refresh_images(self):

        self.image_list.clear()

        if self.current_sample_id is None:
            return

        sample = self.manager.samples[
            self.current_sample_id
        ]

        for image_path in sample["images"]:

            pixmap = QPixmap(image_path)

            if pixmap.isNull():
                continue

            scaled_pixmap = pixmap.scaled(
                150,
                150,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )

            item = QListWidgetItem()

            item.setIcon(
                QIcon(scaled_pixmap)
            )

            item.setText(
                os.path.basename(image_path)
            )

            self.image_list.addItem(item)

    def add_images(self):

        if self.current_sample_id is None:
            return

        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Images",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if not files:
            return

        self.manager.add_images(
            self.current_sample_id,
            files
        )

        self.refresh_images()

    def analyze_sample(self):
        self.statusBar().showMessage(
            "Analyzing Images..."
        )

        try:
            if self.current_sample_id is None:
                return

            sample = self.manager.samples[
                self.current_sample_id
            ]

            image_paths = sample["images"]

            if len(image_paths) == 0:
                return

            self.progress_bar.setValue(10)

            self.statusBar().showMessage(
                "Analysis Complete"
            )

            result = self.predictor.predict_instance(
                image_paths
            )

            cam_result = self.predictor.predict_with_cam(
                result["representative_image"]
            )

            self.current_original = cam_result[
                "original"
            ]

            self.current_clahe = cam_result[
                "clahe"
            ]

            self.current_swin_overlay = cam_result[
                "swin_overlay"
            ]

            self.current_dense_overlay = cam_result[
                "cnn_overlay"
            ]

            self.progress_bar.setValue(80)

            self.lbl_prediction.setText(
                f"Prediction: {result['prediction']}"
            )

            self.lbl_confidence.setText(
                f"Confidence: {result['confidence'] * 100:.2f}%"
            )

            self.lbl_images.setText(
                f"Images Used: {result['num_images']}"
            )
            self.lbl_alpha.setText(
                f"DenseNet Attention: "
                f"{cam_result['alpha'] * 100:.2f}%"
            )

            self.lbl_beta.setText(
                f"Swin Attention: "
                f"{cam_result['beta'] * 100:.2f}%"
            )

            self.lbl_dominant.setText(
                f"Representative Image: "
                f"{os.path.basename(result['representative_image'])}"
            )

            self.show_probabilities(
                result["probabilities"]
            )

            self.display_numpy_image(
                cam_result["original"],
                self.original_tab
            )

            self.display_numpy_image(
                cam_result["clahe"],
                self.clahe_tab
            )

            self.display_numpy_image(
                cam_result["swin_overlay"],
                self.swin_overlay_label
            )

            self.display_numpy_image(
                cam_result["cnn_overlay"],
                self.cnn_overlay_label
            )

            self.progress_bar.setValue(95)

            self.update_results_table(
                result["prediction"],
                result["confidence"]
            )
            QTimer.singleShot(
                1000,
                lambda: self.progress_bar.setValue(0)
            )
            self.latest_report_data = {

                "prediction":
                    result["prediction"],

                "confidence":
                    result["confidence"] * 100,

                "alpha":
                    cam_result["alpha"] * 100,

                "beta":
                    cam_result["beta"] * 100,

                "image":
                    result["representative_image"]
            }
            self.report_history.append(
                self.latest_report_data.copy()
            )
            print("Report data stored")

        except Exception as e:

            import traceback

            traceback.print_exc()

            print("Analyze Error:", e)
            self.statusBar().showMessage(
                "Analysis Failed"
            )

            self.progress_bar.setValue(0)



    def new_session(self):

        self.manager.clear()

        self.instance_list.clear()

        self.image_list.clear()

        self.current_sample_id = None

        self.current_original = None
        self.current_clahe = None
        self.current_swin_overlay = None
        self.current_dense_overlay = None

        self.progress_bar.setValue(0)

        self.original_tab.clear()

        self.clahe_tab.clear()

        self.swin_overlay_label.clear()
        self.cnn_overlay_label.clear()

        self.lbl_prediction.setText(
            "Prediction: -"
        )

        self.lbl_confidence.setText(
            "Confidence: -"
        )

        self.lbl_images.setText(
            "Images Used: -"
        )

        self.lbl_alpha.setText(
            "DenseNet Attention: -"
        )

        self.lbl_beta.setText(
            "Swin Attention: -"
        )

        self.lbl_dominant.setText(
            "Dominant Source: -"
        )
        self.prob_text.clear()
        self.results_table.setRowCount(0)
        self.statusBar().showMessage(
            "New Session Started"
        )

    def load_logo(self):

        logo_path = resource_path(
            "assets/logo.png"
        )

        if not os.path.exists(
                logo_path
        ):
            return

        pixmap = QPixmap(
            logo_path
        )

        pixmap = pixmap.scaled(
            70,
            70,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.logo_label.setPixmap(
            pixmap
        )

    def update_results_table(
            self,
            prediction,
            confidence
    ):

        instance_name = self.manager.samples[
            self.current_sample_id
        ]["name"]

        for row in range(
                self.results_table.rowCount()
        ):

            item = self.results_table.item(
                row,
                0
            )

            if item and item.text() == instance_name:
                self.results_table.setItem(
                    row,
                    1,
                    QTableWidgetItem(
                        prediction
                    )
                )

                self.results_table.setItem(
                    row,
                    2,
                    QTableWidgetItem(
                        f"{confidence * 100:.2f}"
                    )
                )

                return

        row = self.results_table.rowCount()

        self.results_table.insertRow(
            row
        )

        self.results_table.setItem(
            row,
            0,
            QTableWidgetItem(
                instance_name
            )
        )

        self.results_table.setItem(
            row,
            1,
            QTableWidgetItem(
                prediction
            )
        )

        self.results_table.setItem(
            row,
            2,
            QTableWidgetItem(
                f"{confidence * 100:.2f}"
            )
        )

    def apply_light_theme(self):

        self.setStyleSheet("""

        QMainWindow{
            background:#f4f6f8;
        }

        QWidget{
            background:#f4f6f8;
            color:#202124;
            font-size:10pt;
        }

        QGroupBox{
            background:white;
            border:1px solid #d0d7de;
            border-radius:8px;
            margin-top:12px;
            font-weight:bold;
            padding-top:10px;
        }

        QGroupBox::title{
            subcontrol-origin: margin;
            left:10px;
            padding:0 5px;
            color:#202124;
        }

        QListWidget{
            background:white;
            border:1px solid #d0d7de;
            border-radius:6px;
        }

        QTextEdit{
            background:white;
            border:1px solid #d0d7de;
            border-radius:6px;
            color:#202124;
        }

        QTableWidget{
            background:white;
            border:1px solid #d0d7de;
            gridline-color:#d0d7de;
            alternate-background-color:#f8f9fa;
        }

        QHeaderView::section{
            background:#e9ecef;
            border:1px solid #d0d7de;
            padding:4px;
            font-weight:bold;
        }

        QPushButton{
            background:#1976D2;
            color:white;
            font-weight:bold;
            border:none;
            border-radius:8px;
            padding:10px;
            min-height:30px;
        }

        QPushButton:hover{
            background:#2196F3;
        }

        QPushButton:pressed{
            background:#0D47A1;
        }

        QLabel{
            color:#202124;
            background:transparent;
        }

        QTabWidget::pane{
            border:1px solid #d0d7de;
            background:white;
        }

        QTabBar::tab{
            background:#e9ecef;
            color:#202124;
            padding:8px 16px;
            border:1px solid #d0d7de;
            border-bottom:none;
        }

        QTabBar::tab:selected{
            background:white;
            font-weight:bold;
        }

        QProgressBar{
            border:1px solid #d0d7de;
            border-radius:5px;
            background:white;
            text-align:center;
        }

        QProgressBar::chunk{
            background:#1976D2;
            border-radius:4px;
        }

        QStatusBar{
            background:#e9ecef;
            color:#202124;
        }

        QMenuBar{
            background:#f4f6f8;
            color:#202124;
        }

        QMenuBar::item:selected{
            background:#dbeafe;
        }

        QMenu{
            background:white;
            border:1px solid #d0d7de;
        }

        QMenu::item:selected{
            background:#dbeafe;
        }

        """)

    def show_probabilities(self, probabilities):

        class_names = list(
            self.predictor.loader.idx_to_class.values()
        )

        pairs = list(
            zip(class_names, probabilities)
        )

        pairs.sort(
            key=lambda x: x[1],
            reverse=True
        )

        pairs = pairs[:5]

        lines = []

        for rank, (cls, prob) in enumerate(
                pairs,
                start=1
        ):
            lines.append(
                f"{rank}. {cls} : {prob * 100:.2f}%"
            )

        self.prob_text.setPlainText(
            "\n".join(lines)
        )

    def generate_pdf_report(self):

        print("PDF button clicked")

        if self.latest_report_data is None:
            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder To Save Report"
        )

        if not folder:
            return

        all_results = []

        for row in range(
                self.results_table.rowCount()
        ):

            instance_item = self.results_table.item(
                row,
                0
            )

            prediction_item = self.results_table.item(
                row,
                1
            )

            confidence_item = self.results_table.item(
                row,
                2
            )

            if (
                    instance_item is None
                    or prediction_item is None
                    or confidence_item is None
            ):
                continue

            all_results.append({
                "instance":
                    instance_item.text(),

                "prediction":
                    prediction_item.text(),

                "confidence":
                    confidence_item.text()
            })

        pdf_path = self.report_generator.generate_pdf(
            all_results,
            folder
        )

        QMessageBox.information(
            self,
            "Success",
            f"Report saved:\n{pdf_path}"
        )
        self.statusBar().showMessage(
            "PDF Report Saved"
        )

    def save_current_image(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Save Folder"
        )

        if not folder:
            return

        tab_name = self.tabs.tabText(
            self.tabs.currentIndex()
        )

        try:

            if tab_name == "Original":

                if self.current_original is None:
                    return

                Image.fromarray(
                    self.current_original
                ).save(
                    os.path.join(
                        folder,
                        "original.png"
                    )
                )

            elif tab_name == "CLAHE":

                if self.current_clahe is None:
                    return

                Image.fromarray(
                    self.current_clahe
                ).save(
                    os.path.join(
                        folder,
                        "clahe.png"
                    )
                )

            elif tab_name == "CAM Analysis":

                if self.current_swin_overlay is None:
                    return

                Image.fromarray(
                    self.current_swin_overlay
                ).save(
                    os.path.join(
                        folder,
                        "swin_attention.png"
                    )
                )

                Image.fromarray(
                    self.current_dense_overlay
                ).save(
                    os.path.join(
                        folder,
                        "densenet_attention.png"
                    )
                )

            QMessageBox.information(
                self,
                "Saved",
                "Images saved successfully."
            )
            self.statusBar().showMessage(
                "Images Saved Successfully"
            )

        except Exception as e:

            QMessageBox.warning(
                self,
                "Error",
                str(e)
            )
