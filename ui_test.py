
import sys
import cv2
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QPushButton,
    QLabel,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QHeaderView,
    QMessageBox, QStackedWidget, QDoubleSpinBox, QLineEdit, QTableWidgetItem
)
from PySide6.QtCore import QFile, Qt, QTimer, QObject, QEvent, QSettings
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtUiTools import QUiLoader


BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))   # so "core" and batch_process are always found
UI_PATH = BASE_DIR / "ui" / "main_window_2.ui"

app = QApplication(sys.argv)

loader = QUiLoader()
ui_file = QFile(str(UI_PATH))

if not ui_file.open(QFile.OpenModeFlag.ReadOnly):
    raise RuntimeError(f"Cannot open UI file: {UI_PATH}")

window = loader.load(ui_file)
ui_file.close()

if window is None:
    raise RuntimeError(loader.errorString())


# ------------------------------------------------
# FIND QT DESIGNER WIDGETS
# ------------------------------------------------

def find_widget(widget_type, object_name):
    widget = window.findChild(widget_type, object_name)
    if widget is None:
        raise RuntimeError(
            f"Widget '{object_name}' not found. "
            "Check its objectName in Qt Designer."
        )
    return widget


btn_upload = find_widget(QPushButton, "btnUploadVideo")
btn_analysis = find_widget(QPushButton, "btnStartAnalysis")
btn_play = find_widget(QPushButton, "btnPlayPause")
btn_stop = find_widget(QPushButton, "btnStopVideo")

video_preview = find_widget(QLabel, "videoPreview")
video_time = find_widget(QLabel, "lblVideoTime")
video_slider = find_widget(QSlider, "sliderVideoTimeline")

results_table = find_widget(QTableWidget, "resultsTable")


# ------------------------------------------------
# VIDEO STATE
# ------------------------------------------------

video_capture = None
current_frame = None
video_path = None

fps = 30.0
total_frames = 0
current_frame_index = 0
is_playing = False
is_seeking = False


# ------------------------------------------------
# VIDEO TIMER
# ------------------------------------------------

playback_timer = QTimer()
playback_timer.setTimerType(Qt.TimerType.PreciseTimer)


# ------------------------------------------------
# VIDEO DISPLAY
# ------------------------------------------------

def display_frame(frame):
    global current_frame

    current_frame = frame.copy()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb_frame.shape

    image = QImage(
        rgb_frame.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_RGB888
    ).copy()

    pixmap = QPixmap.fromImage(image)

    scaled_pixmap = pixmap.scaled(
        video_preview.size(),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation
    )

    video_preview.setPixmap(scaled_pixmap)


def refresh_preview():
    if current_frame is not None:
        display_frame(current_frame)


class PreviewResizeFilter(QObject):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            refresh_preview()
        return False


resize_filter = PreviewResizeFilter(window)
video_preview.installEventFilter(resize_filter)


# ------------------------------------------------
# FORMAT VIDEO TIME
# ------------------------------------------------

def format_time(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours:
        return f"{hours:02}:{minutes:02}:{secs:02}"

    return f"{minutes:02}:{secs:02}"


def update_timeline():
    if not is_seeking:
        video_slider.setValue(current_frame_index)

    elapsed = current_frame_index / fps
    duration = total_frames / fps

    video_time.setText(
        f"{format_time(elapsed)} / {format_time(duration)}"
    )


# ------------------------------------------------
# PLAY / PAUSE
# ------------------------------------------------

def pause_video():
    global is_playing

    playback_timer.stop()
    is_playing = False
    btn_play.setText("Play")


def play_pause_video():
    global is_playing, current_frame_index

    if video_capture is None:
        return

    if is_playing:
        pause_video()
        return

    if current_frame_index >= total_frames:
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        current_frame_index = 0

    interval = max(1, round(1000 / fps))

    playback_timer.start(interval)
    is_playing = True
    btn_play.setText("Pause")


# ------------------------------------------------
# PLAY NEXT FRAME
# ------------------------------------------------

def play_next_frame():
    global current_frame_index

    if video_capture is None:
        pause_video()
        return

    success, frame = video_capture.read()

    if not success:
        pause_video()
        QTimer.singleShot(0, lambda: on_video_ended())
        return

    display_frame(frame)

    current_frame_index = int(
        video_capture.get(cv2.CAP_PROP_POS_FRAMES)
    )

    update_timeline()

    if current_frame_index >= total_frames:
        pause_video()
        QTimer.singleShot(0, lambda: on_video_ended())


def on_video_ended():
    """Replaced in the batch section ("Play all in turn")."""
    pass


playback_timer.timeout.connect(play_next_frame)


# ------------------------------------------------
# STOP VIDEO
# ------------------------------------------------

def stop_video():
    global current_frame_index

    if video_capture is None:
        return

    pause_video()

    video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    current_frame_index = 0

    success, frame = video_capture.read()

    if success:
        display_frame(frame)
        current_frame_index = 0

    update_timeline()


# ------------------------------------------------
# SEEK USING VIDEO SLIDER
# ------------------------------------------------

def start_seeking():
    global is_seeking
    is_seeking = True


def finish_seeking():
    global is_seeking

    seek_video(video_slider.value())
    is_seeking = False


def seek_video(frame_number):
    global current_frame_index

    if video_capture is None:
        return

    frame_number = max(
        0, min(int(frame_number), max(0, total_frames - 1))
    )

    video_capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_number
    )

    success, frame = video_capture.read()

    if success:
        display_frame(frame)
        current_frame_index = frame_number
        update_timeline()


video_slider.sliderPressed.connect(start_seeking)
video_slider.sliderReleased.connect(finish_seeking)


# ------------------------------------------------
# UPLOAD VIDEO
# ------------------------------------------------

def open_in_main_player(file_path, title_suffix=""):
    """Load any video file into the Dashboard player. Returns True on success."""
    global video_capture, fps, total_frames, current_frame_index

    candidate = cv2.VideoCapture(str(file_path))

    if not candidate.isOpened():
        QMessageBox.warning(window, "Video Error", "Unable to open the selected video.")
        candidate.release()
        return False

    candidate_frames = int(candidate.get(cv2.CAP_PROP_FRAME_COUNT))
    candidate_fps = float(candidate.get(cv2.CAP_PROP_FPS))

    if candidate_fps <= 0 or candidate_fps > 240:
        candidate_fps = 30.0

    success, frame = candidate.read()

    if not success:
        candidate.release()
        QMessageBox.warning(window, "Video Error", "Unable to read frames from this video.")
        return False

    pause_video()

    if video_capture is not None:
        video_capture.release()

    video_capture = candidate
    total_frames = max(1, candidate_frames)
    fps = candidate_fps
    current_frame_index = 0

    display_frame(frame)

    video_slider.setEnabled(True)
    video_slider.setRange(0, max(0, total_frames - 1))
    video_slider.setValue(0)

    btn_play.setEnabled(True)
    btn_stop.setEnabled(True)

    window.setWindowTitle(f"Traffic Analysis Studio - {Path(file_path).name}{title_suffix}")

    update_timeline()
    return True


def upload_video():
    global video_path

    file_path, _ = QFileDialog.getOpenFileName(
        window,
        "Select Traffic Video",
        str(BASE_DIR / "videos"),
        "Video Files (*.mp4 *.avi *.mov *.mkv)"
    )

    if not file_path:
        return

    if not open_in_main_player(file_path):
        return

    video_path = file_path
    btn_analysis.setEnabled(True)
    reset_view_toggle()     # a new video has no analysed version yet


# ------------------------------------------------
# INITIAL UI CONFIGURATION
# ------------------------------------------------

btn_play.setEnabled(False)
btn_stop.setEnabled(False)
btn_analysis.setEnabled(False)

video_slider.setEnabled(False)
video_slider.setRange(0, 0)

video_time.setText("00:00 / 00:00")

results_table.horizontalHeader().setSectionResizeMode(
    QHeaderView.ResizeMode.Stretch
)



# -------- FULL NOTEBOOK BACKEND: THREAD + RESULTS + GRAPH EXPORTS --------
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QProgressBar, QComboBox, QHBoxLayout, QWidget, QDialog, QVBoxLayout
import shutil

class AnalysisWorker(QThread):
    progress_changed = Signal(int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, video):
        super().__init__()
        self.video = video

    def run(self):
        try:
            from core.notebook_backend import run_full_analysis
            result = run_full_analysis(self.video, progress=self.progress_changed.emit)
            self.completed.emit(result)
        except Exception as exc:
            import traceback
            self.failed.emit(traceback.format_exc())

worker = None
analysis_result = None
progress_bar = window.findChild(QProgressBar, "progressAnalysis")
status_label = window.findChild(QLabel, "lblProcessingState")
count_label = window.findChild(QLabel, "lblVehicleCount")
speed_label = window.findChild(QLabel, "lblAverageSpeed")
risk_label = window.findChild(QLabel, "lblRiskCount")
tracked_label = window.findChild(QLabel, "lblTrackedCount")
btn_csv = window.findChild(QPushButton, "btnExportCSV")
btn_video_export = window.findChild(QPushButton, "btnExportVideo")

# Reuse the actual controls designed on the Graphs and Information pages.
graph_select = find_widget(QComboBox, "cmbGraphType")
btn_view_graph = find_widget(QPushButton, "btnViewGraph")
btn_export_graph = find_widget(QPushButton, "btnExportGraph")
btn_export_excel = find_widget(QPushButton, "btnExportExcel")
graph_preview = find_widget(QLabel, "lblGraphPreview")




# Fixed navigation: use page objects, not numeric indices (Designer page order differs).
stacked_widget = find_widget(QStackedWidget, "stackedWidget")
nav_entries = [
    ("btnDashboard", "pageDashboard"),
    ("btnInformationPage", "pageInformation"),
    ("btnGraphsPage", "pageGraphs"),
    ("btnProcessedVideoPage", "pageProcessedVideo"),
    ("btnSettingsPage", "pageSettings"),
]
nav_buttons = [(find_widget(QPushButton, b), find_widget(QWidget, p))
               for b, p in nav_entries]

def go_to_page(page):
    stacked_widget.setCurrentWidget(page)
    for button, target in nav_buttons:
        active = (page is target)
        button.setProperty("activePage", active)
        button.style().unpolish(button)
        button.style().polish(button)
        button.update()

for button, page in nav_buttons:
    button.clicked.connect(lambda checked=False, target=page: go_to_page(target))

# Apply an active/hover appearance even if Designer supplied its own stylesheet.
for button, page in nav_buttons:
    button.setStyleSheet("""
        QPushButton { background-color:#203249; color:#E2E8F0;
                      text-align:left; padding:10px 12px; border:0;
                      border-radius:7px; }
        QPushButton:hover { background-color:#345575; color:white; }
        QPushButton[activePage="true"] { background-color:#183B60;
                      border-left:3px solid #38BDF8; color:white; font-weight:bold; }
        QPushButton[activePage="true"]:hover { background-color:#24527C; }
    """)

go_to_page(nav_buttons[0][1])

# Show generated PNG graphs inside the proper graph-preview area.

def show_selected_graph():
    path = graph_select.currentData()

    if not path or not Path(path).is_file():
        graph_preview.clear()
        graph_preview.setText("No graph generated yet")
        return

    pixmap = QPixmap(str(path))

    if pixmap.isNull():
        graph_preview.clear()
        graph_preview.setText("Unable to load graph")
        return

    width = max(1, graph_preview.contentsRect().width())
    height = max(1, graph_preview.contentsRect().height())

    scaled = pixmap.scaled(
        width,
        height,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation
    )

    graph_preview.setPixmap(scaled)


class GraphResizeFilter(QObject):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            show_selected_graph()
        return False

graph_resize_filter = GraphResizeFilter(window)
graph_preview.installEventFilter(graph_resize_filter)
graph_select.currentIndexChanged.connect(lambda _: show_selected_graph())

btn_batch = None   # created in the batch section below

def set_busy(busy):
    btn_analysis.setEnabled(not busy and video_path is not None)
    btn_upload.setEnabled(not busy)
    if btn_batch is not None: btn_batch.setEnabled(not busy)
    if status_label: status_label.setText('● Analysing' if busy else '● Ready')

def finish_analysis(result):
    global worker
    set_busy(False)
    hide_batch_selector()      # now showing a single-video result
    show_results(result, worker.video if worker else video_path)
    QMessageBox.information(window, 'Analysis complete', f"Results saved to:\n{result['output_dir']}")
    worker = None

def show_results(result, source_video=None):
    """Fill the tables, dashboard figures, graphs and processed video from one result,
    then show the analysed video (with boxes) in the Dashboard player."""
    global analysis_result, video_path
    analysis_result = result
    if source_video:
        video_path = str(source_video)
    df = result['counted']
    results_table.setRowCount(min(len(df), 3000))
    from PySide6.QtWidgets import QTableWidgetItem
    cols = [('track_id',''), ('vehicle_type',''), ('speed_kmh','km/h'), ('direction',''), ('turn','')]
    for row_index, row in enumerate(df.head(3000).to_dict('records')):
        for j,(col,_) in enumerate(cols):
            v = row.get(col, '')
            if v is None or str(v).lower() == 'nan': v = ''
            results_table.setItem(row_index, j, QTableWidgetItem(str(v)))
    if tracked_label: tracked_label.setText(f'{len(df)} vehicles (processed)')
    if count_label: count_label.setText(str(len(df)))
    if speed_label:
        vals = df['speed_kmh'].dropna() if 'speed_kmh' in df else []
        speed_label.setText(f'{vals.mean():.1f} km/h (est.)' if len(vals) else '—')
    jump_to_incident._clicked = False
    update_incidents(df)   # "Possible Incident" box: harsh-braking moments to review, not confirmed crashes
    graph_select.clear()
    for item in result.get('graphs', []):
        graph_select.addItem(Path(item).stem.replace('_', ' ').title(), str(item))
    show_selected_graph()
    for b,enabled in ((btn_csv,bool(result.get('csv_files'))),(btn_video_export,bool(result.get('annotated_video'))),
                      (btn_export_excel,bool(result.get('excel'))),(btn_view_graph,bool(result.get('graphs'))),(btn_export_graph,bool(result.get('graphs')))):
        if b: b.setEnabled(enabled)
    load_processed_video(result.get('annotated_video'))
    show_analysed_on_dashboard(result.get('annotated_video'))

def fail_analysis(message):
    global worker
    set_busy(False)
    if progress_bar: progress_bar.setValue(0)
    QMessageBox.critical(window, 'Analysis failed', message[-3500:])
    worker = None

def begin_analysis():
    global worker
    if not video_path or (worker and worker.isRunning()): return
    pause_video()
    set_busy(True)
    if progress_bar: progress_bar.setValue(0)
    worker = AnalysisWorker(video_path)
    if progress_bar: worker.progress_changed.connect(progress_bar.setValue)
    worker.completed.connect(finish_analysis)
    worker.failed.connect(fail_analysis)
    worker.start()

def save_copy(source, caption):
    if not source: return
    target, _ = QFileDialog.getSaveFileName(window, caption, Path(source).name, 'All Files (*)')
    if target:
        if Path(target).resolve() != Path(source).resolve(): shutil.copy2(source,target)

def current_graph():
    return graph_select.currentData()

def view_graph():
    path = current_graph()
    if not path: return
    dlg = QDialog(window)
    dlg.setWindowTitle(Path(path).name)
    dlg.resize(1000, 750)
    layout = QVBoxLayout(dlg)
    label = QLabel()
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    pix = QPixmap(str(path))
    label.setPixmap(pix.scaled(950, 680, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    layout.addWidget(label)
    dlg.exec()

btn_analysis.clicked.connect(begin_analysis)
btn_view_graph.clicked.connect(view_graph)
btn_export_graph.clicked.connect(lambda: save_copy(current_graph(), 'Export graph'))
btn_export_excel.clicked.connect(lambda: save_copy(analysis_result.get('excel') if analysis_result else None, 'Export Excel'))
if btn_csv: btn_csv.clicked.connect(lambda: save_copy(next((p for p in analysis_result['csv_files'] if p.endswith('_vehicles.csv')), None) if analysis_result else None, 'Export CSV'))
# Annotated video has a dedicated viewer and export button below.
for b in (btn_csv,btn_video_export,btn_view_graph,btn_export_graph,btn_export_excel):
    if b: b.setEnabled(False)
# Independent processed-video playback (original Dashboard player is unchanged).
processed_preview = find_widget(QLabel, "processedVideoPreview")
processed_time = find_widget(QLabel, "lblProcessedTime")
processed_slider = find_widget(QSlider, "sliderProcessedTimeline")
processed_play = find_widget(QPushButton, "btnProcessedPlayPause")
processed_stop = find_widget(QPushButton, "btnProcessedStop")
processed_export = find_widget(QPushButton, "btnExportProcessedVideo")
processed_capture = None
processed_frame = None
processed_fps = 25.0
processed_count = 0
processed_index = 0
processed_seeking = False
processed_timer = QTimer(window)

# Allow previews to shrink without enlarging the application
for preview in (graph_preview, processed_preview):
    preview.setMinimumSize(0, 0)
    preview.setSizePolicy(
        QSizePolicy.Policy.Ignored,
        QSizePolicy.Policy.Expanding
    )
    preview.setScaledContents(False)
    preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
    
def processed_pause():
    processed_timer.stop()
    processed_play.setText("Play")


def processed_display(frame):
    global processed_frame

    processed_frame = frame.copy()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape

    image = QImage(
        rgb.data,
        w,
        h,
        ch * w,
        QImage.Format.Format_RGB888
    ).copy()

    pixmap = QPixmap.fromImage(image)

    width = max(1, processed_preview.contentsRect().width())
    height = max(1, processed_preview.contentsRect().height())

    scaled = pixmap.scaled(
        width,
        height,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation
    )

    processed_preview.setPixmap(scaled)


def processed_timeline():
    if not processed_seeking:
        processed_slider.setValue(min(processed_index, processed_slider.maximum()))
    processed_time.setText(f"{format_time(processed_index / processed_fps)} / "
                           f"{format_time(processed_count / processed_fps)}")

def processed_next():
    global processed_index
    if processed_capture is None:
        processed_pause()
        return
    ok, frame = processed_capture.read()
    if not ok:
        processed_pause()
        return
    processed_display(frame)
    processed_index = int(processed_capture.get(cv2.CAP_PROP_POS_FRAMES))
    processed_timeline()
    if processed_index >= processed_count:
        processed_pause()

def processed_play_pause():
    global processed_index
    if processed_capture is None:
        return
    if processed_timer.isActive():
        processed_pause()
        return
    if processed_index >= processed_count:
        processed_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        processed_index = 0
    processed_timer.start(max(1, round(1000 / processed_fps)))
    processed_play.setText("Pause")

def processed_seek(frame_number):
    global processed_index
    if processed_capture is None:
        return
    frame_number = max(0, min(int(frame_number), processed_count - 1))
    processed_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = processed_capture.read()
    if ok:
        processed_display(frame)
        processed_index = frame_number
        processed_timeline()

def processed_reset():
    processed_pause()
    processed_seek(0)

def load_processed_video(path):
    global processed_capture, processed_fps, processed_count, processed_index
    processed_pause()
    if processed_capture is not None:
        processed_capture.release()
        processed_capture = None
    processed_play.setEnabled(False)
    processed_stop.setEnabled(False)
    processed_slider.setEnabled(False)
    processed_export.setEnabled(False)
    if not path or not Path(path).is_file():
        processed_preview.setText("No processed video available")
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        processed_preview.setText("Unable to open processed video")
        cap.release()
        return
    processed_capture = cap
    processed_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    if not (0 < processed_fps <= 240):
        processed_fps = 25.0
    processed_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    processed_index = 0
    processed_slider.setRange(0, processed_count - 1)
    processed_play.setEnabled(True)
    processed_stop.setEnabled(True)
    processed_slider.setEnabled(True)
    processed_export.setEnabled(True)
    processed_seek(0)

class ProcessedResizeFilter(QObject):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize and processed_frame is not None:
            processed_display(processed_frame)
        return False

processed_resize_filter = ProcessedResizeFilter(window)
processed_preview.installEventFilter(processed_resize_filter)
processed_timer.timeout.connect(processed_next)
processed_play.clicked.connect(processed_play_pause)
processed_stop.clicked.connect(processed_reset)
processed_slider.sliderPressed.connect(lambda: processed_pause())

def begin_processed_seek():
    global processed_seeking
    processed_seeking = True

def end_processed_seek():
    global processed_seeking
    processed_seek(processed_slider.value())
    processed_seeking = False

processed_slider.sliderPressed.connect(begin_processed_seek)
processed_slider.sliderReleased.connect(end_processed_seek)
processed_export.clicked.connect(lambda: save_copy(
    analysis_result.get('annotated_video') if analysis_result else None,
    'Export processed video'))
load_processed_video(None)

# Settings are persisted locally. Backend processing settings will be wired
# separately; saving a choice must not be mistaken for applying it to YOLO.
settings_store = QSettings("TrafficAnalysisStudio", "TrafficAnalysisStudio")
setting_device = find_widget(QComboBox, "cmbProcessingDevice")
setting_confidence = find_widget(QDoubleSpinBox, "spinDetectionConfidence")
setting_output = find_widget(QLineEdit, "txtOutputFolder")
setting_browse = find_widget(QPushButton, "btnBrowseOutput")
setting_save = find_widget(QPushButton, "btnSaveSettings")

setting_device.setCurrentText(settings_store.value("device", "Auto"))
# Detection confidence is removed from the Settings page: the analysis always uses
# the backend's own value (CONF_MIN = 0.25 in core/notebook_backend.py).
def _hide_with_label(widget, keyword):
    widget.hide()
    parent = widget.parentWidget()
    lay = parent.layout() if parent else None
    # form layout: hide the label paired with this field
    if lay is not None and hasattr(lay, "labelForField"):
        lbl = lay.labelForField(widget)
        if lbl is not None:
            lbl.hide()
            return
    # otherwise hide any label in the same parent that mentions the keyword
    for lbl in parent.findChildren(QLabel) if parent else []:
        if keyword in lbl.text().lower() and lbl.parentWidget() is parent:
            lbl.hide()

_hide_with_label(setting_confidence, "confidence")
setting_output.setText(str(settings_store.value(
    "output_dir", str(Path.home() / "Documents" / "Traffic Analysis Studio" / "outputs"))))

def browse_output():
    path = QFileDialog.getExistingDirectory(window, "Choose output folder", setting_output.text())
    if path:
        setting_output.setText(path)

def save_settings():
    settings_store.setValue("device", setting_device.currentText())
    settings_store.setValue("output_dir", setting_output.text())
    QMessageBox.information(window, "Settings saved",
        "Preferences saved. Device and output-folder overrides "
        "will take effect after they are connected to the notebook backend.")

setting_browse.clicked.connect(browse_output)
setting_save.clicked.connect(save_settings)

# -------------------------------------------------------------------------


# ------------------------------------------------
# DASHBOARD: ORIGINAL / ANALYSED VIDEO TOGGLE
# After analysis the Dashboard player switches to the annotated video (boxes, IDs,
# vehicle types, trails). This button switches back and forth.
# ------------------------------------------------
btn_view_toggle = QPushButton("Show Original")
btn_view_toggle.setObjectName("btnViewToggle")
btn_view_toggle.setToolTip("Switch the Dashboard player between the original and the analysed video")
btn_view_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
btn_view_toggle.setStyleSheet("""
    QPushButton { background-color:#0E7490; color:white; font-weight:bold;
                  border:0; border-radius:6px; padding:6px 12px; }
    QPushButton:hover { background-color:#0891B2; }
""")
showing_analysed = False
analysed_video_path = None


def _place_after(anchor, new_widget):
    parent = anchor.parentWidget()
    stack = [parent.layout()] if parent and parent.layout() else []
    while stack:
        lay = stack.pop()
        idx = lay.indexOf(anchor)
        if idx >= 0:
            if hasattr(lay, "insertWidget"):
                lay.insertWidget(idx + 1, new_widget)
            else:
                lay.addWidget(new_widget)
            return True
        stack += [lay.itemAt(k).layout() for k in range(lay.count()) if lay.itemAt(k).layout()]
    return False

if not _place_after(btn_stop, btn_view_toggle):
    btn_view_toggle.setParent(btn_stop.parentWidget())
    btn_view_toggle.move(btn_stop.x() + btn_stop.width() + 8, btn_stop.y())
btn_view_toggle.hide()


def reset_view_toggle():
    global showing_analysed, analysed_video_path
    showing_analysed = False
    analysed_video_path = None
    btn_view_toggle.hide()


def show_analysed_on_dashboard(path):
    global showing_analysed, analysed_video_path
    if not path or not Path(path).is_file():
        reset_view_toggle()
        return
    analysed_video_path = path
    if open_in_main_player(path, "  [ANALYSED]"):
        showing_analysed = True
        btn_view_toggle.setText("Show Original")
        btn_view_toggle.show()
        go_to_page(nav_buttons[0][1])        # make sure the Dashboard is visible
        play_pause_video()                   # start playing straight away


def toggle_dashboard_view():
    global showing_analysed
    if showing_analysed:
        if video_path and open_in_main_player(video_path):
            showing_analysed = False
            btn_view_toggle.setText("Show Analysed")
    elif analysed_video_path and open_in_main_player(analysed_video_path, "  [ANALYSED]"):
        showing_analysed = True
        btn_view_toggle.setText("Show Original")

btn_view_toggle.clicked.connect(toggle_dashboard_view)


# ------------------------------------------------
# POSSIBLE INCIDENT (replaces "Risk Events" on the Dashboard)
# Finds moments where vehicles braked hard, using the backend's own harsh-braking
# flags (max_decel_time_s). Several vehicles braking hard together ranks higher.
# This is a pointer for review, NOT confirmed crash detection.
# Click the box to jump the analysed video to that moment; click again for the next one.
# ------------------------------------------------
INCIDENT_GAP_S = 2.0       # harsh-braking events closer than this are one incident
INCIDENT_LEAD_S = 2.0      # start playback this many seconds before the incident
incidents = []             # [dict(start, end, vehicles, ids, peak_decel)]
incident_pos = -1

risk_caption = None
if risk_label is not None:
    for lbl in risk_label.parentWidget().findChildren(QLabel):
        if lbl is not risk_label and "risk" in lbl.text().lower():
            risk_caption = lbl
            break
if risk_caption is not None:
    risk_caption.setText("Possible Incident")


def find_incidents(df):
    if df is None or len(df) == 0 or "max_decel_time_s" not in df or "accel_class" not in df:
        return []
    hb = df[df["accel_class"].astype(str).str.startswith("Harsh braking")
            & df["max_decel_time_s"].notna()].sort_values("max_decel_time_s")
    groups, cur = [], []
    for row in hb.itertuples():
        t = float(row.max_decel_time_s)
        if cur and t - cur[-1][0] > INCIDENT_GAP_S:
            groups.append(cur); cur = []
        cur.append((t, row))
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        decels = [float(r.max_decel_ms2) for _, r in g if str(r.max_decel_ms2) != "nan"]
        out.append(dict(start=g[0][0], end=g[-1][0], vehicles=len(g),
                        ids=[f"{int(r.track_id)} {r.vehicle_type}" for _, r in g],
                        peak_decel=min(decels) if decels else None))
    # most vehicles first, then hardest braking
    out.sort(key=lambda e: (-e["vehicles"], e["peak_decel"] if e["peak_decel"] is not None else 0))
    return out


def _incident_text(i):
    e = incidents[i]
    span = format_time(e["start"]) if e["end"] - e["start"] < 1 else \
        f"{format_time(e['start'])}–{format_time(e['end'])}"
    return span


def _show_incident_caption():
    if risk_caption is None:
        return
    if not incidents:
        risk_caption.setText("Possible Incident")
        return
    e = incidents[max(0, incident_pos)]
    n = len(incidents)
    who = "1 vehicle" if e["vehicles"] == 1 else f"{e['vehicles']} vehicles"
    prefix = f"{max(0, incident_pos) + 1}/{n} · " if n > 1 else ""
    risk_caption.setText(f"Possible Incident ({prefix}{who}) · click to view")


def update_incidents(df):
    global incidents, incident_pos
    incidents = find_incidents(df)
    incident_pos = 0 if incidents else -1
    if risk_label is None:
        return
    if not incidents:
        risk_label.setText("None flagged")
        risk_label.setToolTip("No harsh braking was found. This does not prove there was no crash.")
    else:
        risk_label.setText(_incident_text(0))
        tips = []
        for k, e in enumerate(incidents, 1):
            pk = f", peak braking {e['peak_decel']:.1f} m/s²" if e["peak_decel"] is not None else ""
            tips.append(f"{k}. {_incident_text(k - 1)}: {e['vehicles']} vehicle(s){pk}\n   "
                        + ", ".join(e["ids"][:6]))
        risk_label.setToolTip(
            "Moments where vehicles braked hard (possible incident, not confirmed crash detection).\n"
            "Click to jump the analysed video there; click again for the next one.\n\n" + "\n".join(tips))
    _show_incident_caption()


def jump_to_incident():
    global incident_pos, showing_analysed
    if not incidents:
        return
    # each click moves to the next incident (the first click shows the top-ranked one)
    if getattr(jump_to_incident, "_clicked", False):
        incident_pos = (incident_pos + 1) % len(incidents)
    jump_to_incident._clicked = True
    e = incidents[incident_pos]
    if not showing_analysed and analysed_video_path:
        if open_in_main_player(analysed_video_path, "  [ANALYSED]"):
            showing_analysed = True
            btn_view_toggle.setText("Show Original")
    go_to_page(nav_buttons[0][1])
    pause_video()
    seek_video(int(max(0.0, e["start"] - INCIDENT_LEAD_S) * fps))
    risk_label.setText(_incident_text(incident_pos))
    _show_incident_caption()
    play_pause_video()


class IncidentClickFilter(QObject):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.MouseButtonRelease:
            jump_to_incident()
            return True
        return False


if risk_label is not None:
    incident_click = IncidentClickFilter(window)
    risk_box = risk_label.parentWidget()
    # Only make the whole card clickable if it holds just this metric
    # (not, say, the whole status panel with the other figures).
    others = [l for l in (count_label, speed_label, tracked_label) if l is not None]
    if any(risk_box.isAncestorOf(l) for l in others):
        click_targets = [risk_label] + ([risk_caption] if risk_caption else [])
    else:
        click_targets = [risk_box] + risk_box.findChildren(QLabel)
    for w in click_targets:
        w.installEventFilter(incident_click)
        w.setCursor(Qt.CursorShape.PointingHandCursor)
    risk_label.setText("—")


_orig_upload_video = upload_video
def upload_video():
    """A new video has no incidents yet."""
    global incidents, incident_pos
    _orig_upload_video()
    if video_path and analysed_video_path is None:
        incidents, incident_pos = [], -1
        jump_to_incident._clicked = False
        if risk_label is not None:
            risk_label.setText("—")
            risk_label.setToolTip("")
        if risk_caption is not None:
            risk_caption.setText("Possible Incident")


# ------------------------------------------------
# BATCH RESULTS: CHOOSE A VIDEO / PLAY ALL IN TURN
# ------------------------------------------------
from PySide6.QtWidgets import QCheckBox
batch_entries = []        # [(name, output_folder, source_path)]

batch_select = QComboBox()
batch_select.setObjectName("cmbBatchVideo")
batch_select.setToolTip("Choose which batch video's results to view and play")
batch_select.setMinimumWidth(220)
batch_select.setStyleSheet("""
    QComboBox { background-color:#203249; color:#E2E8F0; border:1px solid #345575;
                border-radius:6px; padding:5px 10px; }
    QComboBox QAbstractItemView { background-color:#203249; color:#E2E8F0;
                selection-background-color:#345575; }
""")
chk_play_all = QCheckBox("Play all in turn")
chk_play_all.setToolTip("When an analysed video ends, play the next one in the list")
chk_play_all.setStyleSheet("QCheckBox { color:#E2E8F0; padding-left:6px; }")

if not _place_after(btn_view_toggle, batch_select):
    batch_select.setParent(btn_stop.parentWidget())
if not _place_after(batch_select, chk_play_all):
    chk_play_all.setParent(btn_stop.parentWidget())
batch_select.hide()
chk_play_all.hide()


def hide_batch_selector():
    batch_entries.clear()
    batch_select.blockSignals(True)
    batch_select.clear()
    batch_select.blockSignals(False)
    batch_select.hide()
    chk_play_all.hide()
    chk_play_all.setChecked(False)


def fill_batch_selector(summary, last_result):
    hide_batch_selector()
    for r in summary:
        ok = r.get("status") == "Done" or str(r.get("status", "")).startswith("Skipped")
        if ok and r.get("output_folder") and r.get("source_path"):
            batch_entries.append((r["video"], r["output_folder"], r["source_path"]))
    if not batch_entries:
        return
    batch_select.blockSignals(True)
    for n, (name, _, _) in enumerate(batch_entries, 1):
        batch_select.addItem(f"{n}/{len(batch_entries)}  {name}")
    batch_select.blockSignals(False)
    batch_select.show()
    chk_play_all.setVisible(len(batch_entries) > 1)
    # start on the last video processed in this run (or the last in the list)
    start = len(batch_entries) - 1
    if last_result:
        for k, (_, _, src) in enumerate(batch_entries):
            if Path(src) == Path(last_result.get("source_video", "")):
                start = k
    batch_select.blockSignals(True)
    batch_select.setCurrentIndex(start)
    batch_select.blockSignals(False)
    select_batch_video(start)


def select_batch_video(index):
    if not (0 <= index < len(batch_entries)):
        return
    name, folder, source = batch_entries[index]
    try:
        from batch_process import load_saved_result
        result = load_saved_result(folder, source)
    except Exception as exc:
        QMessageBox.warning(window, "Batch results", f"Could not load results for {name}:\n{exc}")
        return
    show_results(result, source)
    if status_label and not (batch_worker and batch_worker.isRunning()):
        status_label.setText(f"● Viewing {index + 1}/{len(batch_entries)}: {name[:40]}")


batch_select.currentIndexChanged.connect(select_batch_video)


def on_video_ended():
    """Play all in turn: move to the next analysed video when one finishes."""
    if not (chk_play_all.isChecked() and chk_play_all.isVisible() and showing_analysed):
        return
    nxt = batch_select.currentIndex() + 1
    if nxt < batch_select.count():
        batch_select.setCurrentIndex(nxt)      # loads its results and starts playing
    elif status_label:
        status_label.setText("● Played all batch videos")


# ------------------------------------------------
# BATCH PROCESSING (folder of videos)
# Uses batch_process.run_batch, the same code as the command-line script.
# ------------------------------------------------
from PySide6.QtWidgets import QCheckBox

class BatchWorker(QThread):
    video_started = Signal(int, int, str)       # index, total, file name
    video_progress = Signal(int, int, int)      # index, total, percent of this video
    video_finished = Signal(int, int, object)   # index, total, summary row
    completed = Signal(object, str, object)     # summary rows, summary xlsx, last result
    failed = Signal(str)

    def __init__(self, videos, skip_done):
        super().__init__()
        self.videos = videos
        self.skip_done = skip_done
        self.stop_requested = False

    def run(self):
        try:
            from batch_process import run_batch
            summary, xlsx, last = run_batch(
                self.videos, skip_done=self.skip_done,
                on_video_start=lambda i, n, v: self.video_started.emit(i, n, v.name),
                on_progress=lambda i, n, p: self.video_progress.emit(i, n, int(p)),
                on_video_done=lambda i, n, row: self.video_finished.emit(i, n, row),
                should_stop=lambda: self.stop_requested)
            self.completed.emit(summary, xlsx, last)
        except Exception:
            import traceback
            self.failed.emit(traceback.format_exc())

batch_worker = None


def _insert_next_to(anchor, new_widget):
    """Place new_widget straight after anchor in whatever layout Qt Designer used."""
    parent = anchor.parentWidget()
    layout = parent.layout() if parent else None
    stack = [layout] if layout else []
    while stack:
        lay = stack.pop()
        idx = lay.indexOf(anchor)
        if idx >= 0:
            if hasattr(lay, "insertWidget"):
                lay.insertWidget(idx + 1, new_widget)
            else:                                   # grid / form layout
                lay.addWidget(new_widget)
            return True
        for k in range(lay.count()):
            child = lay.itemAt(k).layout()
            if child:
                stack.append(child)
    return False


btn_batch = QPushButton("Batch Folder")
btn_batch.setObjectName("btnBatchFolder")
btn_batch.setToolTip("Analyse every video in a folder, one after another")
btn_batch.setSizePolicy(btn_analysis.sizePolicy())
btn_batch.setMinimumHeight(max(btn_analysis.minimumHeight(), btn_analysis.sizeHint().height(), 40))
btn_batch.setCursor(Qt.CursorShape.PointingHandCursor)
btn_batch.setStyleSheet("""
    QPushButton { background-color:#6D28D9; color:white; font-weight:bold;
                  border:0; border-radius:6px; padding:8px 14px; }
    QPushButton:hover { background-color:#7C3AED; }
    QPushButton:disabled { background-color:#3B3363; color:#A5A0C0; }
""")
if not _insert_next_to(btn_analysis, btn_batch):
    btn_batch.setParent(btn_analysis.parentWidget())
    btn_batch.move(btn_analysis.x(), btn_analysis.y() + btn_analysis.height() + 8)
    btn_batch.show()


def set_batch_running(running):
    btn_upload.setEnabled(not running)
    btn_analysis.setEnabled(not running and video_path is not None)
    btn_batch.setEnabled(True)
    btn_batch.setText("Cancel Batch" if running else "Batch Folder")
    if running and status_label:
        status_label.setText('● Loading analysis libraries...')


def begin_batch():
    global batch_worker
    if batch_worker and batch_worker.isRunning():
        # Second click = cancel. The current video finishes; the rest are skipped.
        batch_worker.stop_requested = True
        btn_batch.setEnabled(False)
        btn_batch.setText("Cancelling...")
        if status_label: status_label.setText('● Cancelling after current video')
        return
    if worker and worker.isRunning():
        return

    from batch_process import find_videos, duplicate_names, DEFAULT_OUT
    folder = QFileDialog.getExistingDirectory(window, "Choose a folder of traffic videos",
                                              str(BASE_DIR / "videos"))
    if not folder:
        return

    # Options dialog: include sub-folders / skip videos already analysed
    dlg = QDialog(window)
    dlg.setWindowTitle("Batch processing")
    lay = QVBoxLayout(dlg)
    lay.addWidget(QLabel(f"Folder:\n{folder}"))
    chk_sub = QCheckBox("Include sub-folders")
    chk_skip = QCheckBox("Skip videos that already have results")
    chk_skip.setChecked(True)
    lay.addWidget(chk_sub)
    lay.addWidget(chk_skip)
    row = QHBoxLayout()
    ok_btn, cancel_btn = QPushButton("Continue"), QPushButton("Cancel")
    ok_btn.clicked.connect(dlg.accept)
    cancel_btn.clicked.connect(dlg.reject)
    row.addStretch(1); row.addWidget(cancel_btn); row.addWidget(ok_btn)
    lay.addLayout(row)
    if not dlg.exec():
        return

    videos = find_videos(folder, chk_sub.isChecked())
    if not videos:
        QMessageBox.warning(window, "Batch processing", "No .mp4, .avi, .mov or .mkv videos found in that folder.")
        return
    dupes = duplicate_names(videos)
    if dupes:
        names = "\n".join(str(v) for vs in dupes.values() for v in vs)
        QMessageBox.warning(window, "Batch processing",
                            "These videos share a name, so their results would overwrite each other. "
                            f"Rename them first:\n\n{names[:2000]}")
        return
    names = "\n".join(f"  • {v.name}" for v in videos[:15])
    more = f"\n  ...and {len(videos) - 15} more" if len(videos) > 15 else ""
    if QMessageBox.question(window, "Batch processing",
                            f"Analyse {len(videos)} video(s)?\n\n{names}{more}\n\n"
                            f"Results go to:\n{DEFAULT_OUT}\n\n"
                            "This can take a long time. The app stays usable for playback.") \
            != QMessageBox.StandardButton.Yes:
        return

    pause_video()
    set_batch_running(True)
    if progress_bar: progress_bar.setValue(0)
    batch_worker = BatchWorker(videos, chk_skip.isChecked())
    batch_worker.video_started.connect(on_batch_video_started)
    batch_worker.video_progress.connect(on_batch_progress)
    batch_worker.completed.connect(finish_batch)
    batch_worker.failed.connect(fail_batch)
    batch_worker.start()


def on_batch_video_started(i, n, name):
    if status_label and not (batch_worker and batch_worker.stop_requested):
        status_label.setText(f'● Batch {i}/{n}: {name[:40]}')


def on_batch_progress(i, n, pct):
    if progress_bar:
        progress_bar.setValue(int(((i - 1) + pct / 100) / n * 100))


def finish_batch(summary, summary_xlsx, last_result):
    global batch_worker
    batch_worker = None
    set_batch_running(False)
    if status_label: status_label.setText('● Ready')
    if progress_bar: progress_bar.setValue(100)
    fill_batch_selector(summary, last_result)
    done = sum(r.get("status") == "Done" for r in summary)
    failed = [r for r in summary if str(r.get("status", "")).startswith("Failed")]
    other = len(summary) - done - len(failed)
    msg = f"Done: {done}   Failed: {len(failed)}   Skipped/cancelled: {other}\n\n"
    if failed:
        msg += "Failed:\n" + "\n".join(f"  • {r['video']}" for r in failed[:10]) + \
               "\n(each has an ERROR.txt in its output folder)\n\n"
    if batch_entries:
        msg += ("The app is showing the last video processed. Use the video list next to "
                "Play/Stop to view any other video, or tick 'Play all in turn'.\n\n")
    msg += f"Summary of all videos:\n{summary_xlsx}"
    (QMessageBox.warning if failed else QMessageBox.information)(window, "Batch complete", msg)


def fail_batch(message):
    global batch_worker
    batch_worker = None
    set_batch_running(False)
    if status_label: status_label.setText('● Ready')
    if progress_bar: progress_bar.setValue(0)
    QMessageBox.critical(window, "Batch failed", message[-3500:])


btn_batch.clicked.connect(begin_batch)

# Stop a single analysis starting while a batch is running
_original_begin_analysis = begin_analysis
def begin_analysis_guarded():
    if batch_worker and batch_worker.isRunning():
        return
    _original_begin_analysis()
btn_analysis.clicked.disconnect()
btn_analysis.clicked.connect(begin_analysis_guarded)

# -------------------------------------------------------------------------

# ------------------------------------------------
# CONNECT BUTTONS
# ------------------------------------------------

btn_upload.clicked.connect(upload_video)
btn_play.clicked.connect(play_pause_video)
btn_stop.clicked.connect(stop_video)


# ------------------------------------------------
# CLEANUP
# ------------------------------------------------

def cleanup():
    playback_timer.stop()
    processed_timer.stop()
    if processed_capture is not None:
        processed_capture.release()

    if video_capture is not None:
        video_capture.release()


app.aboutToQuit.connect(cleanup)


# ------------------------------------------------
# START APPLICATION
# ------------------------------------------------

window.show()

sys.exit(app.exec())
