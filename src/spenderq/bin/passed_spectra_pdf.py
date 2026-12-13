#!/usr/bin/env python3
"""Summary + one PDF page per quasar with all of that quasar's plots.

   python bin/passed_spectra_pdf.py <case_dir> [--mode individual|ratios] [--absorption]

Reads <case_dir>/SUMMARY.csv and the PNGs in each quasar's spenderq_analysis/.
--absorption runs bin/run_absorption.py and adds that plot at the bottom of the page.
It also prints the velocity range of each detected trough, from absorption.py's BI2000.txt.
--mode ratios reads <case>_recon_ratios_norm.csv and recon_norm_ratios/. Each ratio
plot is placed on the quasar whose two epochs have those MJDs. --mode individual
reads the per-epoch flux/reconstruction files and matches them by plate-MJD-fiber.

A page is a PASS when every spectrum of that quasar passed, otherwise FAIL.
A FAIL page also names the emission lines that did not match.
"""

import argparse
import csv
import importlib.util
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import types
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_absorption import ABSORPTION_DIR, MODES  # noqa: E402


def _load_line_scoring():
    """Load the emission-line check without importing the SpenderQ model package."""
    package = Path(__file__).resolve().parents[1]
    root = types.ModuleType("spenderq")
    root.__path__ = [str(package)]
    sys.modules["spenderq"] = root
    for name in ("spectral_lines", "continuum_regions", "multi_epoch.success_criteria"):
        path = package.joinpath(*name.split(".")).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(f"spenderq.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["spenderq.multi_epoch.success_criteria"]


_scoring = _load_line_scoring()
score_emission_lines = _scoring.score_emission_lines

TESTS_DIR = Path(__file__).resolve().parents[1] / "tests"
ANALYSIS = "spenderq_analysis"
PASS_COLOR = "#2f7d4f"
FAIL_COLOR = "#d04545"


def quasar_folder(name):
    """Directory stem: everything before '+' in the quasar name."""
    idx = name.find("+")
    return name[:idx] if idx != -1 else name


def plot_order(path):
    """Rest-frame reconstruction, then observed, then flux over continuum."""
    name = path.name
    if name.endswith("_spenderq_ehvo.png"):
        return 0
    if name.endswith("_spenderq_ehvo_observed.png"):
        return 1
    return 2


def spectrum_id(name):
    """PLATE-MJD-FIBER from a spectrum or recon filename.

    Recon files are spec-PLATE-MJD-FIBER_over_recon.txt, so the fiber token
    is split off the _over_recon suffix before it is compared to SUMMARY.csv.
    A ratio file (MJD_over_MJD_recon.txt) has no plate or fiber, so its id is the stem.
    """
    parts = Path(name).stem.split("-")
    if parts[0] == "spec" and len(parts) >= 4:
        fiber = parts[3].split("_", 1)[0]
        return f"{parts[1]}-{parts[2]}-{fiber}"
    return Path(name).stem


def ratio_pair(name):
    """(MJD_A, MJD_B) from a ratio id such as 56661_over_52428_recon, or None."""
    match = re.fullmatch(r"(\d+)_over_(\d+)_recon", Path(name).stem)
    if match is None:
        return None
    return match.group(1), match.group(2)


def spectrum_mjd(spectrum):
    """MJD from a SUMMARY.csv id, PLATE-MJD-FIBER."""
    parts = spectrum.split("-")
    if len(parts) >= 3 and parts[1].isdigit():
        return parts[1]
    return ""


def absorption_plots(case_dir, mode, dest):
    """Run absorption.py, then save one PNG per spectrum from its output PDF."""
    script = Path(__file__).resolve().parent / "run_absorption.py"
    completed = subprocess.run([sys.executable, str(script), str(case_dir), mode], check=False)
    if completed.returncode != 0:
        print(f"run_absorption.py exited {completed.returncode}; absorption plots left off")
        return None
    pdf_path = ABSORPTION_DIR / "OUTPUT_FILES" / "BI2000.pdf"
    if not pdf_path.is_file():
        print(f"No absorption PDF at {pdf_path}")
        return {}
    try:
        import pymupdf
    except ImportError:
        print("pymupdf is not installed; absorption plots left off")
        return {}
    doc = pymupdf.open(pdf_path)
    csv_name, _ = MODES[mode]
    with (case_dir / csv_name.format(name=case_dir.name)).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    images = {}
    for index, row in enumerate(rows):
        if index >= doc.page_count:
            break
        key = spectrum_id(row["NORM SPECTRA FILE NAME"])
        path = dest / f"{key}_absorption.png"
        doc[index].get_pixmap(dpi=200).save(path)
        images[key] = path
    doc.close()
    return images


def _velocity_numbers(text):
    """Floats printed inside one numpy array, including a wrapped line."""
    return [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]


def absorption_velocity_ranges(path):
    """Spectrum id to (vmin, vmax) pairs from absorption.py's text output.

    A spectrum is absent when absorption.py found no trough. vmin is the
    slower edge and vmax is the faster (more negative) edge, in km/s.
    """
    if not path.is_file():
        print(f"No absorption velocities at {path}")
        return {}
    ranges = {}
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
        name = re.search(r"(spec-\S+|\d+_over_\d+_recon\.txt)", block)
        vmins = re.search(r"vmins:\s*(\[[^\]]*\])", block, re.S)
        vmaxs = re.search(r"vmaxs:\s*(\[[^\]]*\])", block, re.S)
        if name is None or vmins is None or vmaxs is None:
            continue
        pairs = list(zip(_velocity_numbers(vmins.group(1)), _velocity_numbers(vmaxs.group(1))))
        if pairs:
            ranges[spectrum_id(name.group(1))] = pairs
    return ranges


def format_velocity_ranges(pairs):
    """One spectrum's troughs, as '56323 to 59351; ... km/s', or 'none'.

    The sign is only the blueshift direction, so the PDF shows the speed.
    """
    if not pairs:
        return "none"
    spans = "; ".join(f"{abs(vmin):.0f} to {abs(vmax):.0f}" for vmin, vmax in pairs)
    return f"{spans} km/s"


def velocity_note(entries):
    """Velocity ranges for the spectra on one page. Empty when absorption did not run."""
    if not entries:
        return ""
    lines = [f"{spectrum}: {format_velocity_ranges(pairs)}" for spectrum, pairs in entries]
    if len(lines) == 1:
        return f"absorption: {lines[0].split(': ', 1)[1]}"
    return "absorption:\n" + "\n".join(lines)


def _recorded_edges(entries):
    """Every vmin and vmax from one quasar's spectra."""
    return [edge for _, pairs in entries for vmin, vmax in pairs for edge in (vmin, vmax)]


def velocity_half_counts(pages):
    """Split passed quasars into the faster and slower halves of the recorded speeds.

    Edges stay negative in the data: more negative is a faster outflow. The upper
    range is the faster half, below the midpoint, and the lower range is the slower
    half. Returns None when absorption did not run or found no troughs.
    """
    edges = [edge for page in pages for edge in _recorded_edges(page[5])]
    if not edges:
        return None
    fastest, slowest = min(edges), max(edges)
    split = 0.5 * (fastest + slowest)
    n_passed = sum(page[1] for page in pages)
    upper = lower = 0
    for page in pages:
        passed, entries = page[1], page[5]
        if not passed:
            continue
        own = _recorded_edges(entries)
        if not own:
            continue
        midpoint = 0.5 * (min(own) + max(own))
        if midpoint < split:
            upper += 1
        else:
            lower += 1
    return fastest, slowest, split, upper, lower, n_passed


def load_redshifts(case_dir):
    """Quasar name to redshift from the case list CSV, the file with a Quasar Name column."""
    redshifts = {}
    for path in sorted(case_dir.glob("*.csv")):
        if path.name == "SUMMARY.csv":
            continue
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "Quasar Name" not in reader.fieldnames:
                continue
            for row in reader:
                redshifts[row["Quasar Name"].strip()] = float(row["Redshift"].strip())
    return redshifts


def recon_txt(case_dir, quasar, spectrum):
    """Saved flux/continuum file for one spectrum, passed folder first, then the individual folder."""
    name = f"spec-{spectrum}_over_recon.txt"
    for path in (
        case_dir / quasar_folder(quasar) / "passed-success-criteria" / name,
        case_dir / "recon_norm_individual" / name,
    ):
        if path.is_file():
            return path
    return None


def spectrum_snr(case_dir, quasar, spectrum, redshift):
    """Median per-pixel S/N redward of Lyα. S/N is flux/recon divided by its error."""
    path = recon_txt(case_dir, quasar, spectrum)
    if path is None:
        return None
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 3:
        return None
    with path.open(encoding="utf-8") as fh:
        header = fh.readline()
    wave = data[:, 0] if "wave_rest" in header else data[:, 0] / (1.0 + redshift) if redshift else data[:, 0]
    snr = data[:, 1] / data[:, 2]
    use = np.isfinite(snr) & (data[:, 2] > 0) & (data[:, 1] > 0)
    if redshift is not None and "wave_rest" not in header:
        use &= wave > 1216.0
    elif "wave_rest" in header:
        use &= data[:, 0] > 1216.0
    if np.count_nonzero(use) < 20:
        return None
    return float(np.median(snr[use]))


def failed_lines_for_spectrum(case_dir, quasar, spectrum, redshift):
    """Emission lines in this spectrum that did not match its reconstruction."""
    path = recon_txt(case_dir, quasar, spectrum)
    if path is None or redshift is None:
        return []
    with path.open(encoding="utf-8") as fh:
        header = fh.readline()
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[0] == 0:
        return []
    wave_rest = data[:, 0] if "wave_rest" in header else data[:, 0] / (1.0 + redshift)
    check = score_emission_lines(wave_rest, data[:, 1])
    return [line["name"] for line in check["lines"] if line["matched"] is False]


def failed_line_note(misses):
    """One line of text naming the lines that failed. A quasar with several spectra keeps the spectrum id."""
    present = [(spectrum, names) for spectrum, names in misses if names]
    if not present:
        return ""
    if len(present) == 1 and len(misses) == 1:
        return ", ".join(present[0][1])
    return "; ".join(f"{spectrum}: {', '.join(names)}" for spectrum, names in present)


def attach_ratio_results(pages, absorption, velocities):
    """Add each ratio's absorption plot and troughs to the quasar that owns both MJDs.

    A ratio file is named MJD_A_over_MJD_B_recon.txt. It belongs on the page whose
    SUMMARY.csv rows include both of those MJDs. Returns how many plots were placed.
    """
    velocities = velocities or {}
    keys = list(dict.fromkeys([*absorption, *velocities]))
    attached = 0
    claimed = set()
    for page in pages.values():
        mjds = page["mjds"]
        matched = []
        for key in keys:
            pair = ratio_pair(key)
            if pair is None or key in claimed:
                continue
            if pair[0] in mjds and pair[1] in mjds:
                matched.append(key)
                claimed.add(key)
        for key in matched:
            plot = absorption.get(key)
            if plot is not None:
                page["plots"].append(plot)
                attached += 1
        if velocities:
            page["velocities"] = [(key, velocities.get(key, [])) for key in matched]
    return attached


def quasar_pages(case_dir, absorption=None, velocities=None, mode="individual"):
    """(quasar, passed, plot paths, failed-line note, velocity note, velocity entries, redshift, S/N).

    passed is True only if every row passed. The failed-line note names emission
    lines that did not match, empty when every tested line matched. The velocity
    note lists absorption.py troughs for each spectrum, empty when absorption did not run.
    In ratios mode the troughs and the extra plot belong to the epoch-vs-epoch ratio files.
    """
    absorption = absorption or {}
    redshifts = load_redshifts(case_dir)
    pages = {}
    order = []
    attached = 0
    with (case_dir / "SUMMARY.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row["Quasar"].strip()
            if name not in pages:
                pages[name] = {
                    "passed": True, "plots": [], "misses": [], "velocities": [], "snr": [], "mjds": set(),
                }
                order.append(name)
            spectrum = row["Spectrum"].strip()
            mjd = spectrum_mjd(spectrum)
            if mjd:
                pages[name]["mjds"].add(mjd)
            passed = row["Passed?"].strip().upper() == "Y"
            pages[name]["passed"] &= passed
            if not passed:
                pages[name]["misses"].append(
                    (spectrum, failed_lines_for_spectrum(case_dir, name, spectrum, redshifts.get(name)))
                )
            if mode != "ratios" and velocities is not None:
                pages[name]["velocities"].append((spectrum, velocities.get(spectrum, [])))
            snr = spectrum_snr(case_dir, name, spectrum, redshifts.get(name))
            if snr is not None:
                pages[name]["snr"].append(snr)
            folder = case_dir / quasar_folder(name) / ANALYSIS
            found = sorted(folder.glob(f"spec-{spectrum}_*.png"), key=plot_order)
            if not found:
                print(f"  [skip] no plots for {spectrum} in {folder}")
            if mode != "ratios":
                extra = absorption.get(spectrum)
                if extra is not None:
                    found.append(extra)
                    attached += 1
            pages[name]["plots"].extend(found)
    if mode == "ratios" and (absorption or velocities is not None):
        attached = attach_ratio_results(pages, absorption, velocities)
    if absorption:
        print(f"Attached {attached} of {len(absorption)} absorption plots")
    return [
        (
            name,
            pages[name]["passed"],
            pages[name]["plots"],
            failed_line_note(pages[name]["misses"]),
            velocity_note(pages[name]["velocities"]),
            pages[name]["velocities"],
            redshifts.get(name),
            pages[name]["snr"],
        )
        for name in order
    ]


def format_runtime(seconds):
    """Wall-clock duration as hours, minutes, and seconds."""
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours} h")
    if hours or minutes:
        parts.append(f"{minutes} min")
    parts.append(f"{secs} s")
    return " ".join(parts)


# SpenderQ qso.dr1.hiz was trained on 2.1 < z < 3.5, exclusive of the endpoints.
TRAIN_Z_MIN = 2.1
TRAIN_Z_MAX = 3.5


def in_training_redshift(redshift):
    return redshift is not None and TRAIN_Z_MIN < redshift < TRAIN_Z_MAX


def training_redshift_lines(pages):
    """Failure share and pass rate inside and outside the training redshifts.

    A quasar with no redshift is left out of both groups. Pass rate is passes
    over quasars in that group. Failure share is failures in that group over
    all failures that have a redshift.
    """
    known = [page for page in pages if page[6] is not None]
    inside = [page for page in known if in_training_redshift(page[6])]
    outside = [page for page in known if not in_training_redshift(page[6])]
    fail_in = sum(not page[1] for page in inside)
    fail_out = sum(not page[1] for page in outside)
    n_fail = fail_in + fail_out
    pass_in = sum(page[1] for page in inside)
    pass_out = sum(page[1] for page in outside)

    def percent(count, total):
        return 100.0 * count / total if total else 0.0

    span = f"{TRAIN_Z_MIN:g} < z < {TRAIN_Z_MAX:g}"
    return [
        f"Failures inside {span}: {fail_in} of {n_fail} ({percent(fail_in, n_fail):.0f}% of failures)",
        f"Failures outside {span}: {fail_out} of {n_fail} ({percent(fail_out, n_fail):.0f}% of failures)",
        f"Pass rate inside {span}: {pass_in} of {len(inside)} ({percent(pass_in, len(inside)):.0f}%)",
        f"Pass rate outside {span}: {pass_out} of {len(outside)} ({percent(pass_out, len(outside)):.0f}%)",
    ]


def write_summary_page(pdf, pages, analyze_seconds=None, pdf_seconds=None):
    """First page: how many quasars passed, then the passes in each velocity half."""
    total = len(pages)
    n_passed = sum(page[1] for page in pages)
    percent = 100.0 * n_passed / total if total else 0.0
    lines = [f"# of quasars with passed reconstructions: {n_passed} ({percent:.0f}%)"]
    lines.extend(training_redshift_lines(pages))
    halves = velocity_half_counts(pages)
    if halves is not None:
        fastest, slowest, split, upper, lower, n_passed = halves

        def share(count):
            return 100.0 * count / n_passed if n_passed else 0.0

        lines.append(f"Recorded velocities: {abs(slowest):.0f} to {abs(fastest):.0f} km/s")
        lines.append(
            f"Upper range ({abs(split):.0f} to {abs(fastest):.0f} km/s): "
            f"{upper} passes ({share(upper):.0f}% of passes)"
        )
        lines.append(
            f"Lower range ({abs(slowest):.0f} to {abs(split):.0f} km/s): "
            f"{lower} passes ({share(lower):.0f}% of passes)"
        )
    if analyze_seconds is not None:
        lines.append(f"analyze_ehvo.py: {format_runtime(analyze_seconds)}")
    if pdf_seconds is not None:
        lines.append(f"passed_spectra_pdf.py: {format_runtime(pdf_seconds)}")
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.92, "\n\n".join(lines), fontsize=14, ha="left", va="top")
    pdf.savefig(fig)
    plt.close(fig)


def page_raster_dpi(fig, placed):
    """Dpi at which each PNG keeps its own pixels once it is fitted on the page.

    The page is saved as a raster of those images. The default 100 dpi stores
    about a quarter of the pixels in a 200 dpi analysis plot.
    """
    fig.canvas.draw()
    dpi = fig.dpi
    for ax, width, height in placed:
        bbox = ax.get_window_extent()
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        scale = min(bbox.width / fig.dpi / width, bbox.height / fig.dpi / height)
        if scale > 0:
            dpi = max(dpi, 1.0 / scale)
    return dpi


PAGE_WIDTH_IN = 8.5
RATIO_CONTENT_WIDTH_IN = 8.05
RATIO_LEFT_IN = 0.22
RATIO_TITLE_IN = 0.28
RATIO_PLOT_PAD_IN = 0.14


def _ratio_page_height(heights, n_fail_lines, n_velocity_lines):
    """Page height in inches. Each plot is full width at its own aspect ratio."""
    header = 0.78 + 0.26 * n_fail_lines
    footer = 0.34 + 0.22 * n_velocity_lines
    body = sum(RATIO_TITLE_IN + height for height in heights)
    pads = RATIO_PLOT_PAD_IN * max(len(heights) - 1, 0)
    return max(11.0, header + body + pads + footer), header


def _write_quasar_page(pdf, name, passed, plots, failed_lines, velocities, redshift, snr):
    """Writes the full page with stacked plots."""
    label = "P" if passed else "F"
    wrapped = textwrap.wrap(failed_lines, width=70) if failed_lines and not passed else []
    velocity_lines = []
    for line in (velocities.splitlines() if velocities else []):
        velocity_lines.extend(textwrap.wrap(line, width=96) or [line])
    loaded = [(path, mpimg.imread(path)) for path in plots]
    heights = [
        RATIO_CONTENT_WIDTH_IN * image.shape[0] / image.shape[1]
        for _, image in loaded
    ]
    page_h, header = _ratio_page_height(heights, len(wrapped), len(velocity_lines))
    fig = plt.figure(figsize=(PAGE_WIDTH_IN, page_h), dpi=100)

    def at(x_in, y_in):
        return x_in / PAGE_WIDTH_IN, y_in / page_h

    fig.text(*at(0.22, page_h - 0.28), label, color=PASS_COLOR if passed else FAIL_COLOR,
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(*at(PAGE_WIDTH_IN - 0.22, page_h - 0.28), name, fontsize=14, ha="right", va="top")
    details = []
    if redshift is not None:
        details.append(f"z = {redshift:.3f}")
    if snr:
        details.append("S/N = " + ", ".join(f"{value:.1f}" for value in snr))
    if details:
        fig.text(*at(PAGE_WIDTH_IN - 0.22, page_h - 0.54), "    ".join(details),
                 fontsize=12, ha="right", va="top")
    if wrapped:
        fig.text(
            *at(0.22, page_h - 0.72), "\n".join(wrapped),
            color=FAIL_COLOR, fontsize=14, ha="left", va="top", linespacing=1.35,
        )
    if velocity_lines:
        fig.text(
            *at(0.22, 0.16), "\n".join(velocity_lines),
            color="0.1", fontsize=11, ha="left", va="bottom", linespacing=1.35,
        )

    cursor = page_h - header
    placed = []
    width_frac = RATIO_CONTENT_WIDTH_IN / PAGE_WIDTH_IN
    left_frac = RATIO_LEFT_IN / PAGE_WIDTH_IN
    for (path, image), height in zip(loaded, heights):
        fig.text(*at(RATIO_LEFT_IN, cursor - 0.04), path.name,
                 fontsize=9, color="0.35", ha="left", va="top")
        cursor -= RATIO_TITLE_IN + height
        ax = fig.add_axes([left_frac, cursor / page_h, width_frac, height / page_h])
        ax.imshow(image, interpolation="nearest", aspect="auto")
        ax.axis("off")
        placed.append((ax, image.shape[1], image.shape[0]))
        cursor -= RATIO_PLOT_PAD_IN
    pdf.savefig(fig, dpi=page_raster_dpi(fig, placed))
    plt.close(fig)


def write_pdf(pages, outpath, analyze_seconds=None, pdf_started=None):
    """A summary page, then one page per quasar. PASS or FAIL is at the top left.

    A FAIL page follows the label with the emission lines that did not match.
    When absorption ran, each detected velocity range is printed at the bottom of the page.
    """
    outpath.parent.mkdir(parents=True, exist_ok=True)
    quasar_path = outpath.with_name(f".{outpath.stem}.quasars.pdf")
    with PdfPages(quasar_path) as pdf:
        for name, passed, plots, failed_lines, velocities, _entries, redshift, snr in pages:
            if not plots:
                continue
            _write_quasar_page(pdf, name, passed, plots, failed_lines, velocities, redshift, snr)
    pdf_seconds = None if pdf_started is None else time.perf_counter() - pdf_started
    summary_path = outpath.with_name(f".{outpath.stem}.summary.pdf")
    with PdfPages(summary_path) as pdf:
        write_summary_page(pdf, pages, analyze_seconds, pdf_seconds)
    import pymupdf
    summary = pymupdf.open(summary_path)
    quasars = pymupdf.open(quasar_path)
    summary.insert_pdf(quasars)
    summary.save(outpath, garbage=4, deflate=True)
    summary.close()
    quasars.close()
    quasar_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    n_pages = sum(bool(page[2]) for page in pages)
    print(f"Saved {outpath} ({n_pages} quasars)")


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--mode", choices=tuple(MODES), default="individual")
    parser.add_argument("--absorption", action="store_true")
    parser.add_argument("--analyze-seconds", type=float, default=None)
    args = parser.parse_args()
    case_dir = args.case_dir.resolve()
    temp = tempfile.TemporaryDirectory() if args.absorption else None
    try:
        absorption = absorption_plots(case_dir, args.mode, Path(temp.name)) if temp else None
        velocities = absorption_velocity_ranges(ABSORPTION_DIR / "OUTPUT_FILES" / "BI2000.txt") if absorption is not None else None
        pages = quasar_pages(case_dir, absorption or {}, velocities, args.mode)
        if not any(page[2] for page in pages):
            print(f"No spectrum plots in {case_dir}")
            return 0
        write_pdf(
            pages,
            TESTS_DIR / f"{case_dir.name}.pdf",
            analyze_seconds=args.analyze_seconds,
            pdf_started=started,
        )
    finally:
        if temp is not None:
            temp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
