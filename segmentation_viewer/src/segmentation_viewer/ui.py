import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QDoubleValidator, QIntValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .qt import bordered, labeled_LUT_slider, CustomComboBox, CollapsibleWidget, FrameStackButtons
from segmentation_viewer.io import RangeStringValidator, range_string_to_list

spacer = (0, 10)  # default spacer size (width, height)


def create_vertical_spacer(spacing=None, hSizePolicy=QSizePolicy.Policy.Fixed, vSizePolicy=QSizePolicy.Policy.Fixed):
    if spacing is None:
        spacing = spacer
    elif np.isscalar(spacing):
        spacing = (np.array(spacer) * spacing).astype(int)
    return QSpacerItem(*spacing, hSizePolicy, vSizePolicy)


class LeftToolbar(QScrollArea):
    def __init__(self, parent: QMainWindow):
        super().__init__(parent=parent)
        self.main_window = parent
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Preferred)

        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.setSpacing(10)
        main_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.lut_widget = self._create_lut_widget()
        self.voxel_size_widget = self._create_voxel_size_widget()
        self.tabbed_menu = self._create_tabbed_menu()
        self.command_line_button = self._create_command_line_button()
        self.save_widget = self._create_save_widget()

        self.set_color_channels(3)  # default to 3 channels

        # Add all components
        for widget in (self.lut_widget, self.voxel_size_widget, self.tabbed_menu, self.command_line_button, self.save_widget):
            main_layout.addWidget(widget)

        self.setWidget(main_widget)
        self.setMinimumWidth(400)
        return self

    def _create_lut_widget(self):
        widget = CollapsibleWidget(header_text='Levels', parent=self)
        widget_bordered = bordered(widget)

        widget.setSpacing(0)

        # Channel checkboxes
        self.channel_checkbox_layout = QVBoxLayout()
        widget.addLayout(self.channel_checkbox_layout)
        widget.addSpacerItem(create_vertical_spacer(0.5))

        # Sliders
        self.slider_layout = QVBoxLayout()
        widget.addLayout(self.slider_layout)

        # Normalize section
        widget.core_layout.addWidget(QLabel('Normalize by:', widget))
        widget.core_layout.addWidget(self._create_normalize_widget())

        # Segmentation overlay
        widget.core_layout.addWidget(self._create_overlay_checkboxes())

        return widget_bordered

    def _create_normalize_widget(self):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self.normalize_frame_button = QRadioButton('Frame', self.main_window)
        self.normalize_stack_button = QRadioButton('Stack', self.main_window)
        self.normalize_custom_button = QRadioButton('LUT', self.main_window)

        for button in (self.normalize_frame_button, self.normalize_stack_button, self.normalize_custom_button):
            layout.addWidget(button)

        self.normalize_type = 'frame'
        return widget

    @property
    def digit_width(self):
        return self.main_window.digit_width

    @property
    def normalize_type(self):
        """Get the state of the normalize buttons. Returns the selected button as a string."""
        button_status = [
            self.normalize_frame_button.isChecked(),
            self.normalize_stack_button.isChecked(),
            self.normalize_custom_button.isChecked(),
        ]
        button_names = np.array(['frame', 'stack', 'lut'])
        return button_names[button_status][0]

    @normalize_type.setter
    def normalize_type(self, value):
        """Set the state of the normalize buttons based on the input string."""
        button_names = np.array(['frame', 'stack', 'lut'])
        button_status = [value == name for name in button_names]
        self.normalize_frame_button.setChecked(button_status[0])
        self.normalize_stack_button.setChecked(button_status[1])
        self.normalize_custom_button.setChecked(button_status[2])

    def _create_overlay_checkboxes(self):
        widget = QWidget()
        layout = QHBoxLayout(widget)

        self.masks_checkbox = QCheckBox('Masks [X]', self.main_window)
        self.outlines_checkbox = QCheckBox('Outlines [Z]', self.main_window)

        layout.addWidget(self.masks_checkbox)
        layout.addWidget(self.outlines_checkbox)

        return widget

    def _create_voxel_size_widget(self):
        widget = QWidget(objectName='bordered')
        layout = QVBoxLayout(widget)

        layout.addWidget(QLabel('Voxel Size (μm):', self.main_window))

        size_layout = QHBoxLayout()
        self.xy_size_input = self._create_size_input()
        self.z_size_input = self._create_size_input()

        for label, input_field in [('XY:', self.xy_size_input), ('Z:', self.z_size_input)]:
            size_layout.addWidget(QLabel(label, self.main_window))
            size_layout.addWidget(input_field)

        layout.addLayout(size_layout)
        return widget

    @property
    def xy_size(self):
        xy_size_text = self.xy_size_input.text()
        if xy_size_text == '':
            return None
        else:
            return float(xy_size_text)

    @xy_size.setter
    def xy_size(self, value):
        self.xy_size_input.setText(str(value))
        self.main_window._update_voxel_size()

    @property
    def z_size(self):
        z_size_text = self.z_size_input.text()
        if z_size_text == '':
            return None
        else:
            return float(z_size_text)

    @z_size.setter
    def z_size(self, value):
        self.z_size_input.setText(str(value))
        self.main_window._update_voxel_size()

    def _create_size_input(self):
        size_input = QLineEdit(self, placeholderText='None')
        size_input.setValidator(QDoubleValidator(bottom=0))
        return size_input

    def _create_tabbed_menu(self):
        self.tabbed_widget = QTabWidget()
        self.current_tab = 0
        tabs = [
            ('Segmentation', self.get_segmentation_tab()),
            ('FUCCI', self.get_FUCCI_tab()),
            ('Tracking', self.get_tracking_tab()),
            ('Volumes', self.get_volumes_tab()),
            ('NDImage', self.get_ndimage_tab())
        ]

        for name, widget in tabs:
            self.tabbed_widget.addTab(widget, name)

        return self.tabbed_widget
    
    def set_color_channels(self, n_color_channels: int):
        self.clear_channel_checkboxes()
        self.clear_LUT_sliders()
        self.add_LUT_sliders(self.slider_layout, n_color_channels)

        if n_color_channels == 1:  # single channel
            self.grayscale_mode()
        else:  # multiple channels
            self.add_channel_checkboxes(self.channel_checkbox_layout, n_color_channels)
            self.multichannel_mode()
        self.update_zstack_dropdown_options(n_color_channels)
        self.channels_validator.max_value = n_color_channels  # set max value for channels prompt validator

    def grayscale_mode(self):
        """Hide multichannel GUI elements when a grayscale image is loaded."""
        self.is_grayscale = True
        self.segmentation_channels_widget.hide()
        self.segmentation_channels_input.setText('') # clear segmentation channels input

    def multichannel_mode(self):
        """Show multichannel GUI elements when an multichannel image is loaded."""
        self.is_grayscale = False
        self.segmentation_channels_widget.show()
        self.show_grayscale_checkbox.setChecked(False)
        self.main_window._show_grayscale_toggled(False)

    def add_LUT_sliders(self, layout, n_sliders: int=1):
        self.LUT_range_sliders = []
        self.LUT_range_labels = []

        for slider_number in range(n_sliders):
            slider_layout, slider, range_labels = labeled_LUT_slider(f'C{slider_number}', parent=self.lut_widget, digit_width=self.digit_width)
            layout.addLayout(slider_layout)
            self.LUT_range_sliders.append(slider)
            self.LUT_range_labels.append(range_labels)

            slider.valueChanged.connect(self.LUT_slider_changed)

    def LUT_slider_changed(self, event):
        """Update the LUTs when the sliders are moved."""
        self.normalize_custom_button.setChecked(True)
        self.main_window._set_LUTs()

    def update_LUT_labels(self):
        """Update the labels next to the LUT sliders with the current values."""
        for slider, labels in zip(self.LUT_range_sliders, self.LUT_range_labels):
            labels[0].setText(str(slider.value()[0]))
            labels[1].setText(str(slider.value()[1]))

    def channel_checks_toggled(self):
        self.main_window._channel_checks_toggled()

    def add_channel_layout(self, channel_layout):
        channels_label = QLabel('Segmentation Channels:', self)
        self.segmentation_channels_input = QLineEdit(self, placeholderText='All')
        self.channels_validator = RangeStringValidator()
        self.segmentation_channels_input.setValidator(self.channels_validator)

        channel_layout.addWidget(channels_label)
        channel_layout.addWidget(self.segmentation_channels_input)

        return channel_layout

    def get_segmentation_tab(self):
        segmentation_tab = QWidget()
        segmentation_layout = QVBoxLayout(segmentation_tab)
        segmentation_layout.setSpacing(5)
        segmentation_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        segment_frame_widget = QWidget(objectName='bordered')
        segment_frame_layout = QVBoxLayout(segment_frame_widget)
        self.cell_diameter = QLineEdit(self, placeholderText='Auto')
        self.cell_diameter.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        self.cell_diameter.setFixedWidth(60)
        self.cell_diameter_layout = QHBoxLayout()
        self.cell_diameter_layout.addWidget(QLabel('Cell Diameter:', self))
        self.cell_diameter_layout.addWidget(self.cell_diameter)

        # channel selection
        self.segmentation_channels_widget = QWidget()
        self.segmentation_channels_widget.setContentsMargins(0, 0, 0, 0)
        self.segmentation_channels_layout = QHBoxLayout(self.segmentation_channels_widget)
        self.segmentation_channels_layout.setContentsMargins(0, 0, 0, 0)
        self.add_channel_layout(self.segmentation_channels_layout) # add "Channels" label and input to the layout

        segmentation_button_layout = QHBoxLayout()
        self.segment_frame_button = QPushButton('Segment Frame', self)
        self.segment_stack_button = QPushButton('Segment Stack', self)
        segmentation_button_layout.addWidget(self.segment_frame_button)
        segmentation_button_layout.addWidget(self.segment_stack_button)

        # segmentation utilities
        segmentation_utils_widget = QWidget(objectName='bordered')
        segmentation_utils_layout = QVBoxLayout(segmentation_utils_widget)
        self.utils_frame_stack = FrameStackButtons('Operate on:', self)
        mend_remove_layout = QHBoxLayout()
        self.mend_gaps_button = QPushButton('Mend Gaps', self)
        self.remove_edge_masks_button = QPushButton('Remove Edge Masks', self)
        mend_remove_layout.addWidget(self.mend_gaps_button)
        mend_remove_layout.addWidget(self.remove_edge_masks_button)
        ROIs_LUTs_layout=QHBoxLayout()
        self.ROIs_label = QLabel('0 ROIs', self)
        self.apply_LUTs_checkbox = QCheckBox('Apply LUTs', self)
        ROIs_LUTs_layout.addWidget(self.ROIs_label)
        ROIs_LUTs_layout.addWidget(self.apply_LUTs_checkbox)
        gap_size_edge_margin_layout = QHBoxLayout()
        gap_size_label = QLabel('Gap Size:', self)
        edge_masks_margin_label = QLabel('Edge Masks Margin:', self)
        self.gap_size = QLineEdit(self, placeholderText='Auto')
        self.gap_size.setValidator(QIntValidator(bottom=0))  # non-negative integers only
        self.edge_masks_margin = QLineEdit(self, placeholderText='1')
        self.edge_masks_margin.setValidator(QIntValidator(bottom=0))  # non-negative integers only
        gap_size_edge_margin_layout.addWidget(gap_size_label)
        gap_size_edge_margin_layout.addWidget(self.gap_size)
        gap_size_edge_margin_layout.addWidget(edge_masks_margin_label)
        gap_size_edge_margin_layout.addWidget(self.edge_masks_margin)
        generate_remove_layout = QHBoxLayout()
        generate_outlines_button = QPushButton('Generate Outlines', self)
        clear_masks_button = QPushButton('Clear Masks', self, objectName='deleteButton')
        generate_remove_layout.addWidget(generate_outlines_button)
        generate_remove_layout.addWidget(clear_masks_button)
        segmentation_button_layout.addWidget(self.mend_gaps_button)
        segmentation_button_layout.addWidget(self.remove_edge_masks_button)

        segment_frame_layout.addLayout(self.cell_diameter_layout)
        segment_frame_layout.addWidget(self.segmentation_channels_widget)
        segment_frame_layout.addSpacerItem(create_vertical_spacer())
        segment_frame_layout.addLayout(ROIs_LUTs_layout)
        segment_frame_layout.addLayout(segmentation_button_layout)

        segmentation_utils_layout.addWidget(self.utils_frame_stack)
        segmentation_utils_layout.addLayout(mend_remove_layout)
        segmentation_utils_layout.addLayout(gap_size_edge_margin_layout)
        segmentation_utils_layout.addLayout(generate_remove_layout)

        segmentation_layout.addWidget(segment_frame_widget)
        segmentation_layout.addWidget(segmentation_utils_widget)

        self.mend_gaps_button.clicked.connect(self.main_window._mend_gaps_action.trigger)
        self.remove_edge_masks_button.clicked.connect(self.main_window._remove_edge_masks_action.trigger)
        self.cell_diameter.textChanged.connect(self.main_window._update_cell_diameter)
        self.segment_frame_button.clicked.connect(self.main_window._segment_frame_action.trigger)
        self.segment_stack_button.clicked.connect(self.main_window._segment_stack_action.trigger)
        generate_outlines_button.clicked.connect(self.main_window._generate_outlines_action.trigger)
        clear_masks_button.clicked.connect(self.main_window._clear_masks_action.trigger)

        return segmentation_tab

    def get_FUCCI_tab(self):
        FUCCI_tab = QWidget()
        FUCCI_tab_layout = QVBoxLayout(FUCCI_tab)
        FUCCI_tab_layout.setSpacing(10)
        FUCCI_tab_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        old_fucci_widget = CollapsibleWidget(header_text='Old FUCCI Classification', parent=self.tabbed_widget)
        old_fucci_border = bordered(old_fucci_widget)

        measure_FUCCI_cp_widget = QWidget(objectName='bordered')
        measure_FUCCI_cp_layout = QVBoxLayout(measure_FUCCI_cp_widget)
        measure_cp_frame_button = QPushButton('Measure Frame', self)
        measure_cp_stack_button = QPushButton('Measure Stack', self)
        cp_red_threshold_label = QLabel('Red Threshold:', self)
        self.cp_red_threshold_input = QLineEdit(self, placeholderText='1')
        self.cp_red_threshold_input.setFixedWidth(60)
        self.cp_red_threshold_input.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        cp_red_threshold_layout = QHBoxLayout()
        cp_red_threshold_layout.addWidget(cp_red_threshold_label)
        cp_red_threshold_layout.addWidget(self.cp_red_threshold_input)
        measure_FUCCI_cp_layout.addLayout(cp_red_threshold_layout)

        cp_green_threshold_label = QLabel('Green Threshold:', self)
        self.cp_green_threshold_input = QLineEdit(self, placeholderText='1')
        self.cp_green_threshold_input.setFixedWidth(60)
        self.cp_green_threshold_input.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        cp_green_threshold_layout = QHBoxLayout()
        cp_green_threshold_layout.addWidget(cp_green_threshold_label)
        cp_green_threshold_layout.addWidget(self.cp_green_threshold_input)
        measure_FUCCI_cp_layout.addLayout(cp_green_threshold_layout)

        fucci_cp_button_layout = QHBoxLayout()
        fucci_cp_button_layout.addWidget(measure_cp_frame_button)
        fucci_cp_button_layout.addWidget(measure_cp_stack_button)
        measure_FUCCI_cp_layout.addLayout(fucci_cp_button_layout)

        get_intensities_button = QPushButton('Get Cell Red/Green Intensities', self)
        get_tracked_FUCCI_button = QPushButton('FUCCI from tracks', self)
        measure_FUCCI_widget = QWidget(objectName='bordered')
        measure_FUCCI_layout = QVBoxLayout(measure_FUCCI_widget)

        red_threshold_layout = QHBoxLayout()
        red_threshold_label = QLabel('Red Threshold:', self)
        self.red_threshold_input = QLineEdit(self, placeholderText='Auto')
        self.red_threshold_input.setFixedWidth(60)
        self.red_threshold_input.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        red_threshold_layout.addWidget(red_threshold_label)
        red_threshold_layout.addWidget(self.red_threshold_input)

        green_threshold_layout = QHBoxLayout()
        green_threshold_label = QLabel('Green Threshold:', self)
        self.green_threshold_input = QLineEdit(self, placeholderText='Auto')
        self.green_threshold_input.setFixedWidth(60)
        self.green_threshold_input.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        green_threshold_layout.addWidget(green_threshold_label)
        green_threshold_layout.addWidget(self.green_threshold_input)

        percent_threshold_layout = QHBoxLayout()
        percent_threshold_label = QLabel('Minimum N/C Ratio:', self)
        self.percent_threshold_input = QLineEdit(self, placeholderText='0.15')
        self.percent_threshold_input.setFixedWidth(60)
        self.percent_threshold_input.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        percent_threshold_layout.addWidget(percent_threshold_label)
        percent_threshold_layout.addWidget(self.percent_threshold_input)

        FUCCI_button_layout = QHBoxLayout()
        FUCCI_button_layout.setSpacing(5)
        FUCCI_frame_button = QPushButton('Measure Frame', self)
        FUCCI_stack_button = QPushButton('Measure Stack', self)
        FUCCI_button_layout.addWidget(FUCCI_frame_button)
        FUCCI_button_layout.addWidget(FUCCI_stack_button)

        annotate_FUCCI_widget = QWidget(objectName='bordered')
        annotate_FUCCI_layout = QVBoxLayout(annotate_FUCCI_widget)
        FUCCI_overlay_layout = QHBoxLayout()
        overlay_label = QLabel('FUCCI overlay: ', self)
        self.FUCCI_dropdown = QComboBox(self)
        self.FUCCI_dropdown.addItems(['None', 'Green', 'Red', 'All'])
        FUCCI_overlay_layout.addWidget(overlay_label)
        FUCCI_overlay_layout.addWidget(self.FUCCI_dropdown)
        # clear FUCCI, propagate FUCCI
        self.propagate_FUCCI_checkbox = QCheckBox('Propagate FUCCI', self)
        self.propagate_FUCCI_checkbox.setEnabled(False)
        clear_frame_button = QPushButton('Clear Frame', self, objectName='deleteButton')
        clear_stack_button = QPushButton('Clear Stack', self, objectName='deleteButton')
        clear_FUCCI_layout = QHBoxLayout()
        clear_FUCCI_layout.addWidget(clear_frame_button)
        clear_FUCCI_layout.addWidget(clear_stack_button)

        measure_FUCCI_layout.addLayout(red_threshold_layout)
        measure_FUCCI_layout.addLayout(green_threshold_layout)
        measure_FUCCI_layout.addLayout(percent_threshold_layout)
        measure_FUCCI_layout.addSpacerItem(create_vertical_spacer())
        measure_FUCCI_layout.addLayout(FUCCI_button_layout)

        annotate_FUCCI_layout.addLayout(FUCCI_overlay_layout)
        annotate_FUCCI_layout.addWidget(self.propagate_FUCCI_checkbox)
        annotate_FUCCI_layout.addSpacerItem(create_vertical_spacer())
        annotate_FUCCI_layout.addLayout(clear_FUCCI_layout)

        old_fucci_widget.addWidget(get_intensities_button)
        old_fucci_widget.addWidget(get_tracked_FUCCI_button)
        old_fucci_widget.addWidget(measure_FUCCI_widget)
        old_fucci_widget.hide_content()

        FUCCI_tab_layout.addWidget(measure_FUCCI_cp_widget)
        FUCCI_tab_layout.addWidget(old_fucci_border)
        FUCCI_tab_layout.addWidget(annotate_FUCCI_widget)

        measure_cp_frame_button.clicked.connect(self.main_window._measure_FUCCI_cellpose_frame)
        measure_cp_stack_button.clicked.connect(self.main_window._measure_FUCCI_cellpose_stack)
        get_intensities_button.clicked.connect(self.main_window.cell_red_green_intensities)
        get_tracked_FUCCI_button.clicked.connect(self.main_window.get_tracked_FUCCI)
        self.FUCCI_dropdown.currentIndexChanged.connect(self.main_window._FUCCI_overlay_changed)
        FUCCI_frame_button.clicked.connect(self.main_window._measure_FUCCI_frame)
        FUCCI_stack_button.clicked.connect(self.main_window._measure_FUCCI_stack)
        self.propagate_FUCCI_checkbox.stateChanged.connect(self.main_window._propagate_FUCCI_toggled)
        clear_frame_button.clicked.connect(self.main_window._clear_FUCCI_frame_action.trigger)
        clear_stack_button.clicked.connect(self.main_window._clear_FUCCI_stack_action.trigger)

        return FUCCI_tab

    @property
    def red_cp_threshold(self):
        red_cp_threshold_text = self.cp_red_threshold_input.text()
        if red_cp_threshold_text == '':
            return 1.0
        else:
            return float(red_cp_threshold_text)

    @property
    def green_cp_threshold(self):
        green_cp_threshold_text = self.cp_green_threshold_input.text()
        if green_cp_threshold_text == '':
            return 1.0
        else:
            return float(green_cp_threshold_text)

    @property
    def red_threshold(self):
        red_threshold_text = self.red_threshold_input.text()
        if red_threshold_text == '':
            return None
        else:
            return float(red_threshold_text)

    @red_threshold.setter
    def red_threshold(self, value):
        if value is None:
            self.red_threshold_input.setText('')
        else:
            self.red_threshold_input.setText(f'{value:.2f}')

    @property
    def green_threshold(self):
        green_threshold_text = self.green_threshold_input.text()
        if green_threshold_text == '':
            return None
        else:
            return float(green_threshold_text)

    @green_threshold.setter
    def green_threshold(self, value):
        if value is None:
            self.green_threshold_input.setText('')
        else:
            self.green_threshold_input.setText(f'{value:.2f}')

    @property
    def percent_threshold(self):
        percent_threshold_text = self.percent_threshold_input.text()
        if percent_threshold_text == '':
            return 0.15
        else:
            return float(percent_threshold_text)

    @percent_threshold.setter
    def percent_threshold(self, value):
        if value is None:
            self.percent_threshold_input.setText('')
        else:
            self.percent_threshold_input.setText(f'{value:.2f}')

    def get_volumes_tab(self):
        self.volumes_tab = QWidget()
        volumes_layout = QVBoxLayout(self.volumes_tab)
        volumes_layout.setSpacing(10)
        volumes_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.volumes_frame_stack = FrameStackButtons('Operate on:', self)

        self.get_heights_layout = QHBoxLayout()
        self.get_heights_button = QPushButton('Measure Heights', self)
        self.volume_button = QPushButton('Measure Volumes', self)
        self.get_heights_layout.addWidget(self.get_heights_button)
        self.get_heights_layout.addWidget(self.volume_button)
        peak_prominence_label = QLabel('Height peak prominence:', self)
        self.peak_prominence = QLineEdit(self, placeholderText='0.01')

        float_01_validator = QDoubleValidator(bottom=0, top=1)
        float_01_validator.setNotation(QDoubleValidator.StandardNotation)
        self.peak_prominence.setValidator(float_01_validator)
        self.peak_prominence.setFixedWidth(60)
        self.peak_prominence_layout = QHBoxLayout()
        self.peak_prominence_layout.addWidget(peak_prominence_label)
        self.peak_prominence_layout.addWidget(self.peak_prominence)
        self.coverslip_prominence_layout = QHBoxLayout()
        coverslip_prominence_label = QLabel('Coverslip peak prominence:', self)
        self.coverslip_prominence = QLineEdit(self, placeholderText='0.01')
        self.coverslip_prominence.setValidator(float_01_validator)
        self.coverslip_prominence.setFixedWidth(60)
        self.coverslip_prominence_layout.addWidget(coverslip_prominence_label)
        self.coverslip_prominence_layout.addWidget(self.coverslip_prominence)
        self.get_spherical_volumes = QPushButton('Compute Spherical Volumes', self)
        self.coverslip_height_label_layout = QHBoxLayout()
        self.measure_coverslip_height_layout1 = QHBoxLayout()
        self.measure_coverslip_height_layout2 = QHBoxLayout()
        coverslip_height_label = QLabel('Coverslip Height (μm):', self)
        self.coverslip_height = QLabel('None', self)
        self.coverslip_height.setFixedWidth(45)
        self.clear_coverslip_height_button = QPushButton('Clear Coverslip', self, objectName='deleteButton')
        self.get_coverslip_height_button = QPushButton('Coverslip Height', self)
        self.get_coverslip_heightmaps_button = QPushButton('Coverslip Heightmap', self)

        zstack_resampling_label = QLabel('Heightmap Z Resampling:', self)
        self.zstack_upsample = QLineEdit(self, placeholderText='1')
        self.zstack_upsample.setValidator(QIntValidator(bottom=1))  # positive integers
        self.zstack_upsample.setFixedWidth(30)
        zstack_resampling_layout = QHBoxLayout()
        zstack_resampling_layout.addWidget(zstack_resampling_label)
        zstack_resampling_layout.addWidget(self.zstack_upsample)

        coverslip_resampling_label = QLabel('Coverslip Resampling:', self)
        xy_ds_label = QLabel('XY: 1/', self)
        z_us_label = QLabel('Z:', self)
        self.cs_xy_downsample = QLineEdit(self, placeholderText='32')
        self.cs_z_upsample = QLineEdit(self, placeholderText='8')
        self.cs_xy_downsample.setValidator(QIntValidator(bottom=1))  # positive integers only
        self.cs_z_upsample.setValidator(QIntValidator(bottom=1))  # positive integers
        self.cs_xy_downsample.setFixedWidth(30)
        self.cs_z_upsample.setFixedWidth(30)

        cs_resampling_layout = QHBoxLayout()
        cs_resampling_layout.addWidget(coverslip_resampling_label)
        cs_resampling_layout.addWidget(xy_ds_label)
        cs_resampling_layout.addWidget(self.cs_xy_downsample)
        cs_resampling_layout.addWidget(z_us_label)
        cs_resampling_layout.addWidget(self.cs_z_upsample)

        self.fit_coverslip_surface_button = QPushButton('Fit Coverslip', self)
        self.coverslip_height_label_layout.addWidget(coverslip_height_label)
        self.coverslip_height_label_layout.addWidget(self.coverslip_height)
        self.measure_coverslip_height_layout1.addWidget(self.get_coverslip_height_button)
        self.measure_coverslip_height_layout1.addWidget(self.get_coverslip_heightmaps_button)
        self.measure_coverslip_height_layout2.addWidget(self.fit_coverslip_surface_button, stretch=2)
        self.measure_coverslip_height_layout2.addWidget(self.clear_coverslip_height_button)

        zstack_channel_layout = QHBoxLayout()
        zstack_channel_label = QLabel('Z-Stack Channel:', self)
        self.zstack_channel_dropdown = QComboBox(self, placeholderText='None')
        zstack_channel_layout.addWidget(zstack_channel_label)
        zstack_channel_layout.addWidget(self.zstack_channel_dropdown)

        volumes_widget = CollapsibleWidget(header_text='Volumes', parent=self.tabbed_widget)
        volumes_border = bordered(volumes_widget)

        volumes_widget.addLayout(zstack_resampling_layout)
        volumes_widget.addLayout(cs_resampling_layout)
        volumes_widget.addWidget(self.get_spherical_volumes)
        volumes_widget.addLayout(self.measure_coverslip_height_layout1)
        volumes_widget.core_layout.addLayout(self.peak_prominence_layout)
        volumes_widget.core_layout.addLayout(self.coverslip_prominence_layout)
        volumes_widget.core_layout.addLayout(self.get_heights_layout)

        volumes_widget.core_layout.addSpacerItem(create_vertical_spacer(1))
        volumes_widget.core_layout.addLayout(self.coverslip_height_label_layout)
        volumes_widget.core_layout.addLayout(self.measure_coverslip_height_layout2)

        volumes_widget.core_layout.addLayout(zstack_channel_layout)
        
        volumes_widget.hide_content()

        volumes_layout.addWidget(self.volumes_frame_stack)
        volumes_layout.addWidget(volumes_border)

        self.volume_button.clicked.connect(self.main_window._measure_volumes_action.trigger)
        self.get_heights_button.clicked.connect(self.main_window._measure_heights_action.trigger)
        self.clear_coverslip_height_button.clicked.connect(self.main_window._clear_coverslip_height_action.trigger)
        self.get_coverslip_height_button.clicked.connect(self.main_window._calibrate_coverslip_height_action.trigger)
        self.get_spherical_volumes.clicked.connect(self.main_window._compute_spherical_volumes_action.trigger)
        self.get_coverslip_heightmaps_button.clicked.connect(self.main_window._measure_coverslip_heightmaps_action.trigger)
        self.fit_coverslip_surface_button.clicked.connect(self.main_window._fit_coverslip_surface_action.trigger)
        return self.volumes_tab

    def get_ndimage_tab(self):
        self.ndimage_tab = QWidget()
        ndimage_layout = QVBoxLayout(self.ndimage_tab)
        ndimage_layout.setSpacing(10)
        ndimage_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.ndimage_frame_stack = FrameStackButtons('Operate on:', self)

        # Input channel
        ndimage_input_layout = QHBoxLayout()
        ndimage_input_label = QLabel('Input channel:', self)
        self.ndimage_input_channel = QLineEdit(self, placeholderText='img')
        ndimage_input_layout.addWidget(ndimage_input_label)
        ndimage_input_layout.addWidget(self.ndimage_input_channel)

        # Output channel
        ndimage_output_layout = QHBoxLayout()
        ndimage_output_label = QLabel('Output channel:', self)
        self.ndimage_output_channel = QLineEdit(self, placeholderText='mean_intensity')
        ndimage_output_layout.addWidget(ndimage_output_label)
        ndimage_output_layout.addWidget(self.ndimage_output_channel)

        # Function: label + combo
        ndimage_function_layout = QHBoxLayout()
        ndimage_function_layout.setSpacing(0)
        ndimage_function_label = QLabel('ndimage.', self)
        self.ndimage_function = QComboBox(self)
        self.ndimage_function.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.ndimage_function.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.ndimage_function.addItems([
            'mean',
            'median',
            'sum',
            'maximum',
            'minimum',
            'variance',
            'std',
        ])
        ndimage_function_layout.addWidget(ndimage_function_label)
        ndimage_function_layout.addWidget(self.ndimage_function)

        # Operation: label + line edit
        ndimage_op_layout = QHBoxLayout()
        ndimage_op_layout.setSpacing(0)
        ndimage_op_label = QLabel('f(x)=', self)
        self.ndimage_op_string = QLineEdit(self, placeholderText='x')
        self.ndimage_op_string.setMinimumWidth(40)
        self.ndimage_op_string.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        ndimage_op_layout.addWidget(ndimage_op_label)
        ndimage_op_layout.addWidget(self.ndimage_op_string, stretch=1)

        ndimage_function_op_layout = QHBoxLayout()
        ndimage_function_op_layout.addLayout(ndimage_function_layout, stretch=0)
        ndimage_function_op_layout.addLayout(ndimage_op_layout, stretch=1)

        # Masks channel
        ndimage_masks_layout = QHBoxLayout()
        ndimage_masks_label = QLabel('Masks channel:', self)
        self.ndimage_masks_channel = QLineEdit(self, placeholderText='masks')
        ndimage_masks_layout.addWidget(ndimage_masks_label)
        ndimage_masks_layout.addWidget(self.ndimage_masks_channel)

        self.compute_ndimage_button = QPushButton('Compute', self)

        # Single non-collapsible bordered container
        ndimage_widget = QWidget(self.tabbed_widget, objectName='bordered')
        ndimage_widget_layout = QVBoxLayout(ndimage_widget)
        ndimage_widget_layout.addLayout(ndimage_input_layout)
        ndimage_widget_layout.addLayout(ndimage_output_layout)
        ndimage_widget_layout.addLayout(ndimage_function_op_layout)
        ndimage_widget_layout.addLayout(ndimage_masks_layout)
        ndimage_widget_layout.addWidget(self.compute_ndimage_button)
        ndimage_border = bordered(ndimage_widget)

        ndimage_layout.addWidget(self.ndimage_frame_stack)
        ndimage_layout.addWidget(ndimage_border)

        self.compute_ndimage_button.clicked.connect(self.main_window._compute_masks_ndimage_action.trigger)
        return self.ndimage_tab

    def get_tracking_tab(self):
        tracking_tab = QWidget()
        tracking_tab_layout = QVBoxLayout(tracking_tab)
        tracking_tab_layout.setSpacing(5)
        tracking_tab_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.tracking_range_layout = QFormLayout()
        range_label = QLabel('Search Range:  ', self)
        memory_label = QLabel('Memory:  ', self)
        self.memory_range = QLineEdit(self, placeholderText='0')
        self.tracking_range = QLineEdit(self, placeholderText='Auto')
        self.tracking_range.setValidator(QDoubleValidator(bottom=0))  # non-negative floats only
        self.memory_range.setValidator(QIntValidator(bottom=0))  # non-negative integers only
        self.tracking_range_layout.addRow(range_label, self.tracking_range)
        self.tracking_range_layout.addRow(memory_label, self.memory_range)

        self.track_centroids_button = QPushButton('Track Centroids', self)
        self.tracking_label = QLabel('0 Tracks', self)

        io_menu = QHBoxLayout()
        self.save_tracking_button = QPushButton('Save Tracking', self)
        self.load_tracking_button = QPushButton('Load Tracking', self)
        io_menu.addWidget(self.save_tracking_button)
        io_menu.addWidget(self.load_tracking_button)

        self.highlight_track_ends_button = QCheckBox('Highlight Track Ends', self)
        self.highlight_mitoses_button = QCheckBox('Highlight Mitoses', self)

        self.show_tracks_label = QLabel('Show Tracks:', self)
        self.show_tracks_combobox = QComboBox(self)
        self.show_tracks_combobox.addItems(['None', 'Selected', 'All'])
        show_tracks_layout = QHBoxLayout()
        show_tracks_layout.addWidget(self.show_tracks_label)
        show_tracks_layout.addWidget(self.show_tracks_combobox)

        track_radio_layout = QHBoxLayout()
        self.track_complete_button = QRadioButton('Complete', self)
        self.track_head_only_button = QRadioButton('Head Only', self)
        self.track_tail_only_button = QRadioButton('Tail Only', self)
        self.track_complete_button.setChecked(True)
        track_radio_layout.addWidget(self.track_complete_button)
        track_radio_layout.addWidget(self.track_head_only_button)
        track_radio_layout.addWidget(self.track_tail_only_button)

        split_particle_button = QPushButton('Split Particle', self)
        delete_particle_label = QLabel('Delete Particle:', self)
        delete_particle_layout = QHBoxLayout()
        delete_head = QPushButton('Head', self)
        delete_tail = QPushButton('Tail', self)
        delete_all = QPushButton('All', self)
        delete_all.setShortcut('Shift+Delete')
        delete_particle_layout.addWidget(delete_head)
        delete_particle_layout.addWidget(delete_tail)
        delete_particle_layout.addWidget(delete_all)
        clear_tracking_button = QPushButton('Clear Tracking', self, objectName='deleteButton')

        get_mitoses_button = QPushButton('Get Mitoses', self)
        add_mitosis_button = QPushButton('Add Mitosis', self)
        delete_mitosis_button = QPushButton('Delete Mitosis', self)
        self.mitoses_label = QLabel('0 Mitoses', self)
        apply_new_weights_button = QPushButton('Apply New Weights', self)
        get_mitoses_button.clicked.connect(self.main_window._get_mitoses_action.trigger)
        add_mitosis_button.clicked.connect(self.main_window._add_mitosis_action.trigger)
        delete_mitosis_button.clicked.connect(self.main_window._delete_mitosis_action.trigger)
        edit_mitoses_layout = QHBoxLayout()
        edit_mitoses_layout.addWidget(add_mitosis_button)
        edit_mitoses_layout.addWidget(delete_mitosis_button)
        apply_new_weights_button.clicked.connect(self.main_window._apply_new_weights_action.trigger)

        self.mitosis_inputs = [QLineEdit(self, placeholderText=text) for text in ['1.5', '1', '1', '1', '1', '1', '1', '1']]
        self.mitoses_config_menu = QFormLayout()
        for label, line in zip(
            [
                'Distance Threshold:',
                'Score Cutoff:',
                'Mother Circularity:',
                'Daughter Circularity:',
                'Centroid Distance:',
                'Centroid Asymmetry:',
                'Centroid Angle:',
                'CoM Displacement:',
            ],
            self.mitosis_inputs,
        ):
            self.mitoses_config_menu.addRow(QLabel(label), line)

        track_centroids_widget = CollapsibleWidget(header_text='Track Centroids', parent=self.tabbed_widget)
        tracking_border = bordered(track_centroids_widget)

        mitoses_widget = CollapsibleWidget(header_text='Mitoses', parent=self.tabbed_widget)
        mitoses_border = bordered(mitoses_widget)

        track_centroids_widget.header_layout.addWidget(self.tracking_label)
        track_centroids_widget.header_layout.addSpacerItem(QSpacerItem(5, 0))
        track_centroids_widget.core_layout.addWidget(self.track_centroids_button)
        track_centroids_widget.core_layout.addWidget(self.highlight_track_ends_button)
        track_centroids_widget.core_layout.addLayout(show_tracks_layout)
        track_centroids_widget.core_layout.addLayout(track_radio_layout)
        track_centroids_widget.core_layout.addLayout(io_menu)
        track_centroids_widget.core_layout.addWidget(clear_tracking_button)
        track_centroids_widget.addLayout(self.tracking_range_layout)
        track_centroids_widget.addWidget(split_particle_button)
        track_centroids_widget.addWidget(delete_particle_label)
        track_centroids_widget.addLayout(delete_particle_layout)
        track_centroids_widget.hide_content()

        mitoses_widget.header_layout.addWidget(self.mitoses_label)
        mitoses_widget.header_layout.addSpacerItem(QSpacerItem(5, 0))
        mitoses_widget.core_layout.addWidget(get_mitoses_button)
        mitoses_widget.core_layout.addWidget(self.highlight_mitoses_button)
        mitoses_widget.core_layout.addLayout(edit_mitoses_layout)
        mitoses_widget.addLayout(self.mitoses_config_menu)
        mitoses_widget.addWidget(apply_new_weights_button)
        mitoses_widget.hide_content()

        tracking_tab_layout.addWidget(tracking_border)
        tracking_tab_layout.addWidget(mitoses_border)

        self.track_centroids_button.clicked.connect(self.main_window._track_centroids_action.trigger)
        self.tracking_range.returnPressed.connect(self.main_window._track_centroids_action.trigger)
        split_particle_button.clicked.connect(self.main_window.split_particle_tracks)
        clear_tracking_button.clicked.connect(self.main_window.clear_tracking)
        self.save_tracking_button.clicked.connect(self.main_window.save_tracking)
        self.load_tracking_button.clicked.connect(self.main_window._load_tracking_action.trigger)
        self.highlight_track_ends_button.stateChanged.connect(self.main_window._update_tracking_overlay)
        self.highlight_mitoses_button.stateChanged.connect(self.main_window._update_tracking_overlay)
        delete_head.clicked.connect(self.main_window.delete_particle_head)
        delete_tail.clicked.connect(self.main_window.delete_particle_tail)
        delete_all.clicked.connect(self.main_window.delete_particle)
        self.show_tracks_combobox.currentIndexChanged.connect(self.main_window._draw_tracks)
        self.track_complete_button.toggled.connect(self.main_window._draw_tracks)
        self.track_head_only_button.toggled.connect(self.main_window._draw_tracks)
        self.track_tail_only_button.toggled.connect(self.main_window._draw_tracks)

        return tracking_tab

    def update_zstack_dropdown_options(self, n_channels: int | None = None):
        self.zstack_channel_dropdown.clear()
        if n_channels is not None:
            self.zstack_channel_dropdown.addItems(np.arange(n_channels).astype(str))
            self.zstack_channel_dropdown.setCurrentIndex(0)

    def update_tracking_label(self, n_tracks: int):
        self.tracking_label.setText(f'{n_tracks} Tracks')

    def update_mitoses_label(self, n_mitoses: int):
        self.mitoses_label.setText(f'{n_mitoses} Mitoses')

    def _create_save_widget(self):
        widget = QWidget(objectName='bordered')
        layout = QGridLayout(widget)
        layout.setVerticalSpacing(5)

        self.save_button = QPushButton('Save', self)
        self.save_as_button = QPushButton('Save As', self)
        self.save_stack = QCheckBox('Save Stack', self)
        self.also_save_tracking = QCheckBox('Save Tracking', self)

        self.save_stack.setChecked(True)

        layout.addWidget(self.save_button, 0, 0)
        layout.addWidget(self.save_as_button, 0, 1)
        layout.addWidget(self.save_stack, 1, 0)
        layout.addWidget(self.also_save_tracking, 1, 1)

        return widget

    def _create_command_line_button(self):
        self.command_line_button = QPushButton('Open Command Line', self)
        return self.command_line_button

    def _connect_signals(self):
        # Normalize signals
        self.normalize_frame_button.toggled.connect(self.main_window._update_display)
        self.normalize_stack_button.toggled.connect(self.main_window._update_display)
        self.normalize_custom_button.toggled.connect(self.main_window._update_display)

        # Segmentation overlay signals
        self.masks_checkbox.stateChanged.connect(self.set_masks_visibility)
        self.outlines_checkbox.stateChanged.connect(self.set_outlines_visibility)

        # Command line signal
        self.command_line_button.clicked.connect(self.main_window._open_command_line)

        # Voxel size signals
        self.xy_size_input.editingFinished.connect(self.main_window._update_voxel_size)
        self.z_size_input.editingFinished.connect(self.main_window._update_voxel_size)

        # Save signals
        self.save_button.clicked.connect(self.main_window._save_action.trigger)
        self.save_as_button.clicked.connect(self.main_window._save_as_action.trigger)

        # Tab switch signal
        self.tabbed_widget.currentChanged.connect(self.tab_switched)

    def set_masks_visibility(self):
        self.main_window.masks_visible = self.masks_checkbox.isChecked()

    def set_outlines_visibility(self):
        self.main_window.outlines_visible = self.outlines_checkbox.isChecked()

    def tab_switched(self, index):
        self.main_window._tab_switched(index)

    def clear_LUT_sliders(self):
        try:
            clear_layout(self.slider_layout)
            for slider in self.LUT_range_sliders:
                slider.deleteLater()
            self.LUT_range_sliders.clear()
        except AttributeError:
            pass

    def clear_channel_checkboxes(self):
        try:
            clear_layout(self.channel_checkbox_layout)
            for checkbox in self.channel_checkboxes:
                checkbox.deleteLater()
            self.channel_checkboxes.clear()
        except AttributeError:
            pass
    
    def add_channel_checkboxes(self, layout, n_checkboxes: int=3):
        color_channels_layout = QHBoxLayout()
        color_channels_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        color_channels_layout.setSpacing(25)
        self.channel_checkboxes = [QCheckBox(f"C{n}", parent=self.lut_widget) for n in np.arange(n_checkboxes)]
        for checkbox in self.channel_checkboxes:
            checkbox.setChecked(True)
            color_channels_layout.addWidget(checkbox) # TODO: maybe a grid layout for many channels

        self.show_grayscale_checkbox = QCheckBox('Grayscale')
        self.show_grayscale_checkbox.setChecked(False)

        layout.addSpacerItem(create_vertical_spacer())
        layout.addLayout(color_channels_layout)
        layout.addSpacerItem(create_vertical_spacer())
        layout.addWidget(self.show_grayscale_checkbox)

        for checkbox in self.channel_checkboxes:
            checkbox.stateChanged.connect(self.channel_checks_toggled)
        self.show_grayscale_checkbox.stateChanged.connect(self.main_window._show_grayscale_toggled)

    @property
    def visible_channels(self):
        if self.is_grayscale:
            return None
        else:
            return [checkbox.isChecked() for checkbox in self.channel_checkboxes]

    @visible_channels.setter
    def visible_channels(self, channels):
        if isinstance(channels, bool):
            channels = [channels] * len(self.channel_checkboxes)
        for checkbox, state in zip(self.channel_checkboxes, channels):
            checkbox.setChecked(state)

    @property
    def LUT_slider_values(self):
        """Get the current values of the LUT sliders."""
        slider_values = [slider.value() for slider in self.LUT_range_sliders]

        return slider_values

    @LUT_slider_values.setter
    def LUT_slider_values(self, bounds):
        for slider, bound in zip(self.LUT_range_sliders, bounds):
            if bound[0] == bound[1]:  # prevent division by zero
                bound = (0, 1)
            slider.blockSignals(True)
            slider.setValue(tuple(bound))
            slider.blockSignals(False)
        self.main_window._set_LUTs(refresh=False)

    def set_LUT_slider_ranges(self, ranges):
        for slider, slider_range in zip(self.LUT_range_sliders, ranges):
            slider.blockSignals(True)
            slider.setRange(*slider_range)
            slider.blockSignals(False)

    @property
    def _visual_settings(self):
        # retrieve the current visual settings
        out = {
            'visible_channels': self.visible_channels,
            'normalize_type': self.normalize_type,
            'masks': self.masks_checkbox.isChecked(),
            'outlines': self.outlines_checkbox.isChecked(),
            'LUTs': self.LUT_slider_values,
        }
        return out

    @_visual_settings.setter
    def _visual_settings(self, settings):
        if settings['visible_channels'] is not None:  # RGB
            self.visible_channels = settings['visible_channels']
        self.normalize_type = settings['normalize_type']
        self.masks_checkbox.setChecked(settings['masks'])
        self.outlines_checkbox.setChecked(settings['outlines'])
        if settings['normalize_type'] == 'lut' and settings['LUTs'] is not None:  # LUT
            self.LUT_slider_values = settings['LUTs']

    @property
    def segmentation_channels(self):
        channels_text = self.segmentation_channels_input.text()
        if channels_text == '':
            return slice(None) # use all channels
        else:
            return range_string_to_list(channels_text)

    @property
    def mitosis_params(self):
        out = []
        for config, default in zip(self.mitosis_inputs, (1.5, 1, 1, 1, 1, 1, 1, 1)):
            text = config.text()
            if text == '':
                out.append(default)
            else:
                out.append(float(text))

        return out[0], out[1], out[2:]


class RightToolbar:
    def __init__(self, parent: QMainWindow):
        self.main_window = parent
        self.last_stat_tab = 0
        self.stat_LUT_type = 'frame'
        self.setup_ui()

    def setup_ui(self):
        self.scroll_area = self._create_scroll_area()
        self._connect_signals()
        return self.scroll_area

    def _create_scroll_area(self):
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Preferred)
        scroll_area.setMinimumWidth(250)

        # Main layout using QSplitter
        main_splitter = QSplitter(Qt.Orientation.Vertical)
        main_splitter.setContentsMargins(5, 10, 10, 10)

        # Add main components
        main_splitter.addWidget(self._create_stat_tabs())
        main_splitter.addWidget(self._create_stat_overlay())
        main_splitter.addWidget(self._create_cell_id_widget())
        main_splitter.setSizes([200, 300, 200])

        scroll_area.setWidget(main_splitter)
        return scroll_area

    def _create_stat_tabs(self):
        self.stat_tabs = QTabWidget()
        tabs = [
            ('Histogram', self.main_window._get_histogram_tab()),
            ('Particle', self.main_window._get_particle_stat_tab()),
            ('Time Series', self.main_window._get_time_series_tab()),
        ]

        for name, widget in tabs:
            self.stat_tabs.addTab(widget, name)

        return self.stat_tabs

    def _create_stat_overlay(self):
        widget = QWidget(objectName='bordered')
        layout = QVBoxLayout(widget)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Segmentation overlay section
        layout.addLayout(self._create_seg_overlay())

        # Normalize section
        layout.addWidget(QLabel('Overlay LUTs:', self.main_window))
        layout.addWidget(self._create_normalize_widget())

        # Slider section
        slider_layout, self.stat_LUT_slider, self.stat_range_labels = labeled_LUT_slider(default_range=(0, 255), parent=self)
        layout.addLayout(slider_layout)

        return widget

    def _create_seg_overlay(self):
        layout = QHBoxLayout()

        self.seg_overlay_label = QLabel('Overlay Statistic:', self.main_window)
        self.seg_overlay_attr = CustomComboBox(self.main_window)
        self.seg_overlay_attr.addItems(['Select Cell Attribute'])

        layout.addWidget(self.seg_overlay_label)
        layout.addWidget(self.seg_overlay_attr)

        return layout

    def _create_normalize_widget(self):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self.stat_frame_button = QRadioButton('Frame', self.main_window)
        self.stat_stack_button = QRadioButton('Stack', self.main_window)
        self.stat_custom_button = QRadioButton('LUT', self.main_window)

        for button in (self.stat_frame_button, self.stat_stack_button, self.stat_custom_button):
            layout.addWidget(button)

        self.stat_frame_button.setChecked(True)
        return widget

    def _create_cell_id_widget(self):
        widget = QWidget(objectName='bordered')
        self.cell_ID_layout = QFormLayout(widget)

        # Cell ID input
        self.selected_cell_prompt = self._create_integer_input()
        self.cell_ID_layout.addRow('Cell ID:', self.selected_cell_prompt)

        # Tracking ID input
        self.selected_particle_prompt = self._create_integer_input()
        self.cell_ID_layout.addRow('Tracking ID:', self.selected_particle_prompt)

        # Properties label
        self.cell_properties_label = QLabel(self.main_window)
        self.cell_ID_layout.addRow(self.cell_properties_label)

        return widget

    def _create_integer_input(self):
        input_field = QLineEdit(self.main_window, placeholderText='None')
        input_field.setValidator(QIntValidator(bottom=0))  # non-negative integers only
        return input_field

    def _connect_signals(self):
        # Tab switching
        self.stat_tabs.currentChanged.connect(self.main_window._stat_tab_switched)

        # Cell selection signals
        for prompt, handler in [
            (self.selected_cell_prompt, self.main_window._cell_prompt_changed),
            (self.selected_particle_prompt, self.main_window._particle_prompt_changed),
        ]:
            prompt.textChanged.connect(handler)
            prompt.returnPressed.connect(handler)

        # Stat overlay signals
        self.seg_overlay_attr.dropdownOpened.connect(self.main_window._get_overlay_attrs)
        self.seg_overlay_attr.activated.connect(self.main_window._new_seg_overlay)
        self.seg_overlay_attr.currentIndexChanged.connect(self.main_window._new_seg_overlay)

        # LUT signals
        self.stat_LUT_slider.valueChanged.connect(self.main_window._stat_LUT_slider_changed)
        for button in (self.stat_frame_button, self.stat_stack_button, self.stat_custom_button):
            button.toggled.connect(self.main_window._update_stat_LUT)


def clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)

        # If it's a widget, delete it
        if item.widget():
            item.widget().deleteLater()
        # If it's a layout, clear and delete it recursively
        elif item.layout():
            clear_layout(item.layout())
            item.layout().deleteLater()
        # If it's a spacer, just remove it (no need to delete)
        else:
            del item


def calculate_range_params(data: np.ndarray) -> tuple[float, float, float]:
    """
    Get the bounds and step size for the range slider based on the data.

    Args:
        data: The data to determine the bounds and step size from

    Returns:
        A tuple containing the minimum value, maximum value, and step size
    """
    data = np.asarray(data)
    if data.size == 0:
        return 0, 1, 1
    data = data[~np.isnan(data)].flatten()
    min_val = np.min(data)
    max_val = np.max(data)
    if min_val == max_val:
        return min_val - 0.5, max_val + 0.5, 0.1
    elif np.issubdtype(data.dtype, np.integer):
        return min_val, max_val, 1
    else:
        if max_val - min_val > 100:  # if the range is large, use integer steps
            min_val = np.floor(min_val)
            max_val = np.ceil(max_val)
            step = 1
        else:
            if data.size > 1e6:
                scale_factor = int(data.size / 1e6)
                data = data[::scale_factor]
            unique_diffs = np.unique(np.diff(np.sort(data)))
            step = unique_diffs[unique_diffs > 0].min()
        return min_val, max_val, step
