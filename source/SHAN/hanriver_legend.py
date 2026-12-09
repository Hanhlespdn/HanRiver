"""Place legends after layout using the displayed data footprint."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from matplotlib.collections import LineCollection, PatchCollection, PathCollection, PolyCollection
from matplotlib.transforms import Bbox


CORNERS = ("upper left", "upper right", "lower left", "lower right",
           "center left", "center right", "upper center", "lower center")
FRAME = {"frameon": True, "facecolor": "white", "edgecolor": ".76",
         "framealpha": 1, "fancybox": False, "borderpad": .45}


@dataclass
class LegendRequest:
    handles: list
    labels: list
    fontsize: float
    ncols: int
    title: str | None = None
    preferred: str = "upper left"

    def options(self, columns):
        return dict(handles=self.handles, labels=self.labels, fontsize=self.fontsize,
                    title_fontsize=self.fontsize, ncols=columns, **FRAME)


def add_legend(ax, handles=None, labels=None, *, fontsize=8, ncol=1,
               preferred="upper left", dock_title=None):
    """Queue an axes legend; placement uses the final transforms at export."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    elif labels is None:
        labels = [item.get_label() for item in handles]
    if handles:
        ax._hanriver_legend = LegendRequest(list(handles), list(labels), fontsize,
                                           ncol, dock_title, preferred)


def add_shared_legend(fig, handles, labels=None, *, fontsize=8, ncol=3):
    if labels is None:
        labels = [item.get_label() for item in handles]
    if handles:
        requests = getattr(fig, "_hanriver_shared_legends", [])
        requests.append(LegendRequest(list(handles), list(labels), fontsize, ncol))
        fig._hanriver_shared_legends = requests


def _padding(box, px):
    return Bbox.from_extents(box.x0-px, box.y0-px, box.x1+px, box.y1+px)


def _visible_image_in_box(image, box):
    """Test cell rectangles, including narrow features hidden by pixel centres."""
    data = np.ma.asarray(image.get_array())
    left, right, bottom, top = image.get_extent()
    if image.origin == "upper":
        bottom, top = top, bottom
    corners = image.get_transform().inverted().transform(box.corners())
    cols = data.shape[1] * (corners[:, 0] - left) / (right - left)
    rows = data.shape[0] * (corners[:, 1] - bottom) / (top - bottom)
    window = data[max(0, floor(rows.min())):max(0, ceil(rows.max())),
                  max(0, floor(cols.min())):max(0, ceil(cols.max()))]
    if not window.size:
        return False
    if window.ndim == 3 and window.shape[2] == 4:
        return bool(np.any(np.ma.filled(window[:, :, 3], 0) > 0))
    return bool(np.any(~np.ma.getmaskarray(window)))


def _has_data(ax, box, renderer):
    for image in ax.images:
        if image.get_visible() and _visible_image_in_box(image, box):
            return True
    for line in ax.lines:
        if not line.get_visible():
            continue
        marker = line.get_marker()
        size = line.get_linewidth() if marker in (None, 'None', '') else line.get_markersize()
        marker_px = renderer.points_to_pixels(size / 2)
        if line.get_path().transformed(line.get_transform()).intersects_bbox(
                _padding(box, marker_px), filled=False):
            return True
    for collection in ax.collections:
        if not collection.get_visible():
            continue
        if isinstance(collection, PathCollection):
            offsets = np.ma.asarray(collection.get_offsets(), dtype=float).filled(np.nan)
            pts = collection.get_offset_transform().transform(offsets)
            radius = renderer.points_to_pixels(np.sqrt(collection.get_sizes().max(initial=0)) / 2)
            if _padding(box, radius).count_contains(pts):
                return True
        elif isinstance(collection, (LineCollection, PatchCollection, PolyCollection)):
            filled = len(collection.get_facecolor()) > 0
            transform = collection.get_transform()
            if any(path.transformed(transform).intersects_bbox(box, filled=filled)
                   for path in collection.get_paths()):
                return True
    for patch in ax.patches:
        if patch.get_visible() and patch.get_path().transformed(patch.get_transform()).intersects_bbox(
                box, filled=patch.get_fill() and patch.get_facecolor()[-1] > 0):
            return True
    return any(t.get_visible() and t.get_window_extent(renderer).overlaps(box) for t in ax.texts)


def _inside_axes(ax, request, renderer):
    locations = (request.preferred, *(loc for loc in CORNERS if loc != request.preferred))
    limit = ax.get_window_extent(renderer)
    legend = ax.legend(loc=locations[0], **request.options(request.ncols))
    for loc in locations:
        legend.set_loc(loc)
        box = _padding(legend.get_window_extent(renderer), renderer.points_to_pixels(2))
        if (box.x0 >= limit.x0 and box.x1 <= limit.x1
                and box.y0 >= limit.y0 and box.y1 <= limit.y1
                and not _has_data(ax, box, renderer)):
            return True
    legend.remove()
    return False


def _legend_band(fig, requests, renderer):
    """Make room inside the figure canvas without changing the data axes scale."""
    width, height = fig.get_size_inches()
    margin = .14
    rows = []
    for request in requests:
        max_cols = max(request.ncols, min(5, len(request.labels)))
        for cols in range(max_cols, 0, -1):
            opts = request.options(cols)
            legend = fig.legend(loc="lower center", title=request.title,
                                bbox_to_anchor=(.5, 0), borderaxespad=0, **opts)
            rect = legend.get_window_extent(renderer)
            legend.remove()
            if rect.width / fig.dpi <= width - 2 * margin or cols == 1:
                rows.append((request, opts, rect.width / fig.dpi, rect.height / fig.dpi))
                break
    band = 2 * margin + sum(row[3] for row in rows) + .10 * (len(rows) - 1)
    new_width = max(width, max(row[2] for row in rows) + 2 * margin)
    new_height = height + band
    offset = (new_width - width) / 2
    original = [(ax, ax.get_position(original=True).frozen()) for ax in fig.axes]
    fig.set_layout_engine(None)
    fig.set_size_inches(new_width, new_height, forward=False)
    for ax, pos in original:
        ax.set_position([(pos.x0 * width + offset) / new_width,
                         (pos.y0 * height + band) / new_height,
                         pos.width * width / new_width, pos.height * height / new_height])
    for label in fig.texts:
        if label.get_transform() is fig.transFigure:
            x, y = label.get_position()
            label.set_position(((x * width + offset) / new_width, (y * height + band) / new_height))
    y = margin
    for request, opts, _, row_height in reversed(rows):
        fig.legend(loc="lower center", title=request.title, bbox_to_anchor=(.5, y / new_height),
                   borderaxespad=0, **opts)
        y += row_height + .10


def place_legends(fig):
    axes = [(ax, ax._hanriver_legend) for ax in fig.axes if hasattr(ax, "_hanriver_legend")]
    shared = getattr(fig, "_hanriver_shared_legends", [])
    if not axes and not shared:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dock = list(shared)
    for ax, request in axes:
        if not _inside_axes(ax, request, renderer):
            if request.title is None and len(axes) > 1:
                request.title = ax.get_title() or ax.get_ylabel()
            dock.append(request)
        del ax._hanriver_legend
    if dock:
        _legend_band(fig, dock, renderer)
    if hasattr(fig, "_hanriver_shared_legends"):
        del fig._hanriver_shared_legends
