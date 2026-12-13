"""
This program creates ML-reconstructed unabsorbed continuua for SDSS quasar spectra
using a modified version of SpenderQ (located in SpenderQ.py). At runtime it asks
"Analyze multi-epoch spectra using ratios?":

    Y  Reconstruct both observations of each quasar, then write epoch vs epoch ratios,
       ratio and difference plots, and recon_norm_ratios/ text files (multi_epoch/).
    N  Reconstruct every observation independently and save its flux / reconstruction
       once, without dividing by another epoch. A spectrum whose emission lines match
       is written to <quasar>/passed-success-criteria/. One that does not match is
       written to recon_norm_individual/.

A CSV row with only one observation is still reconstructed either way.

It then asks "Convert output to rest frame (Y) or keep in observed frame (N)?". Y writes the
wavelength column of the recon_norm_ratios/ or recon_norm_individual/ txt files as
wavelength / (1 + z); N keeps observed wavelengths. Plots are unaffected.

It then asks "Run tests? (Y/N):". Y waits until the run finishes, then writes one PDF to
tests/<case directory name>.pdf: a count of passed quasars, then one page per quasar.
If tests are on, it asks "Include absorption detection via run_absorption.py?". Y runs
that script on the files just written. Multi-epoch (Y) uses <case>_recon_ratios_norm.csv
and the ratio text files in recon_norm_ratios/. Individual epochs (N) use
<case>_recon_norm_individual.csv and recon_norm_individual/. The absorption plot is
added to the bottom of each quasar page, with the detected velocity ranges printed there.

@author: Madaly
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spenderq.multi_epoch.compare import compare_epochs
from spenderq.multi_epoch.ratios import existing_recon_norm_ratio_paths
from spenderq.multi_epoch.success_criteria import (
    EMISSION_LINE_CHECK,
    PASSED_SUBDIR,
    emission_line_check,
    format_emission_line_check,
)
from spenderq.plotting.epoch_plots import masked_forest_pixels, plot_flux_over_continuum, plot_reconstruction
from spenderq.reconstruction.continuum import reconstruct_epoch
from spenderq.reconstruction.outputs import SummaryWriter, save_absorption_csv, save_recon_norm_txt
from spenderq.reconstruction.spectrum_io import get_mjd, plate_mjd_fiber, quasar_dir, read_quasar_csv
from spenderq.spenderq import SpenderQ

########################################################################################################################################

CASE_DIR = Path("dat/Dense_Lya")
#CASE_DIR = Path("dat/Variability/NV/")
CSV_PATH = CASE_DIR / "J2318_list_fits.csv"
#CSV_PATH = CASE_DIR / "NV_variability_list_fits.csv"
SHOW_PLOT = False # Set to True to show all plots
N_WORKERS = 4  # individual spectra reconstructed at once. The ratio path stays one quasar at a time. One worker per machine core reccomended.

########################################################################################################################################

MODEL_NAME = "qso.dr1.hiz"
ANALYSIS_SUBDIR = "spenderq_analysis"  # per-quasar plots (and *_ratio_norm.txt in ratio mode)
RECON_NORM_RATIOS_DIR = CASE_DIR / "recon_norm_ratios"  # Y: case-level epoch-vs-epoch (flux/recon) ratios
RECON_NORM_INDIVIDUAL_DIR = CASE_DIR / "recon_norm_individual"  # N: (flux/recon) spectra, not divided by another epoch


def ask_use_ratios():
    """Prompt user to answer Y or N. True means run the multi-epoch ratio analysis."""
    while True:
        print(f"CASE_DIR: {CASE_DIR.resolve().name}")

        answer = input("Analyze multi-epoch spectra using ratios? (Y/N): ").strip().upper()
        if answer in ("Y", "N"):
            return answer == "Y"
        print("Please enter Y or N.")


def ask_yes_no(prompt):
    """Prompt until the user answers Y or N."""
    while True:
        answer = input(prompt).strip().upper()
        if answer in ("Y", "N"):
            return answer == "Y"
        print("Please enter Y or N.")


def ask_run_tests():
    """Prompt user to answer Y or N. True means build the passed-spectra PDF after the run."""
    return ask_yes_no("Run tests? (Y/N): ")


def ask_include_absorption():
    """Prompt user to answer Y or N. True means run absorption.py and add its plot."""
    return ask_yes_no("Include absorption detection via run_absorption.py? (Y/N): ")


def ask_rest_frame():
    """Prompt user to answer Y or N. True means save the txt outputs in the rest frame."""
    while True:
        answer = input("Convert output to rest frame (Y) or keep in observed frame (N)? ").strip().upper()
        if answer in ("Y", "N"):
            return answer == "Y"
        print("Please enter Y or N.")


def frame_name(rest_frame):
    return "rest" if rest_frame else "observed"


def mark_complete(marker, rest_frame, failure=""):
    """Record the wavelength frame. A failed pair also stores its failure mode on the next line."""
    text = frame_name(rest_frame)
    if failure:
        text += "\n" + failure
    marker.write_text(text + "\n")


def emission_marker(rest_frame, emission_passed):
    """Marker text for one individual epoch: wavelength frame plus the emission line result."""
    flag = "emission-pass" if emission_passed else "emission-fail"
    return f"{frame_name(rest_frame)} {flag}"


def individual_output(rest_frame, marker, case_txt, passed_txt):
    """The one txt path this epoch was written to, or None when the marker is older."""
    if not marker.exists():
        return None
    text = marker.read_text().strip()
    if text == emission_marker(rest_frame, True):
        return passed_txt
    if text == emission_marker(rest_frame, False):
        return case_txt
    return None


def individual_is_up_to_date(marker, fits_path, case_txt, passed_txt, rest_frame):
    """True when this epoch was already reconstructed in the requested frame and the
    txt exists in exactly one place: the quasar passed folder, or recon_norm_individual.

    A marker from before the emission-line check is not up to date. Delete the marker
    to force a reprocess.
    """
    kept = individual_output(rest_frame, marker, case_txt, passed_txt)
    if kept is None:
        return False
    stale = case_txt if kept == passed_txt else passed_txt
    fresh = marker.stat().st_mtime >= fits_path.stat().st_mtime
    return fresh and fits_path.exists() and kept.exists() and not stale.exists()


def is_up_to_date(marker, inputs, outputs, rest_frame=False):
    """True when marker is newer than every input, every output exists, and the outputs
    were written in the requested frame (an empty, older marker means observed).

    Delete the marker to force a reprocess.
    """
    lines = marker.read_text().splitlines() if marker.exists() else []
    first = lines[0].strip() if lines else ""
    return (
        marker.exists()
        and (first or "observed") == frame_name(rest_frame)
        and all(p.exists() and marker.stat().st_mtime >= p.stat().st_mtime for p in inputs)
        and all(p.exists() for p in outputs)
    )


def existing_fits(qso_dir, observations):
    """Paths of the CSV observations that are present in qso_dir."""
    paths = []
    for filename in observations:
        path = qso_dir / filename
        if path.exists():
            paths.append(path)
        else:
            print(f"  [skip] FITS not found: {path}")
    return paths


def reconstruct_and_plot(fits_path, z_qso, model, analysis_dir):
    """Reconstruct one epoch and save the plots made in both modes."""
    epoch = reconstruct_epoch(fits_path, z_qso, model)
    rest_png = plot_reconstruction(epoch, analysis_dir, observed=False, show=SHOW_PLOT)
    observed_png = plot_reconstruction(epoch, analysis_dir, observed=True, show=SHOW_PLOT)
    ratio_png = plot_flux_over_continuum(epoch, analysis_dir, show=SHOW_PLOT)
    n_masked = int(masked_forest_pixels(epoch).sum())
    print(f"{fits_path.name}: normalization={epoch.norm:.4g}")
    print(f"Saved {rest_png} ({n_masked} Ly-alpha forest pixels masked)")
    print(f"Saved {observed_png}")
    print(f"Saved {ratio_png}")
    return epoch


def print_quasar_header(quasar, qso_dir):
    print(f"\n{'='*60}")
    print(f"Quasar: {quasar['name']}  z={quasar['redshift']}")
    print(f"Dir:    {qso_dir}")


def run_quasar_ratios(quasar, model, rest_frame=False, summary=None):
    """Y: reconstruct both epochs and write the epoch-vs-epoch outputs.

    Returns the recon_norm_ratios txt paths (empty if fewer than two spectra are available).
    """
    z_qso = quasar["redshift"]
    qso_dir = CASE_DIR / quasar_dir(quasar["name"])
    analysis_dir = qso_dir / ANALYSIS_SUBDIR
    analysis_dir.mkdir(parents=True, exist_ok=True)

    requested = [qso_dir / filename for filename in quasar["observations"]]
    done = None
    if len(requested) == 2:
        mjd_a, mjd_b = get_mjd(requested[0]), get_mjd(requested[1])
        # One marker per pair so quasars with 3+ epochs run every requested pair.
        done = analysis_dir / f".complete_{mjd_a}_{mjd_b}"
        ratio_txts = existing_recon_norm_ratio_paths(RECON_NORM_RATIOS_DIR, *requested)
        if is_up_to_date(done, requested, ratio_txts, rest_frame):
            print(f"\n{'='*60}\n  [skip] {qso_dir.name} {mjd_a} vs {mjd_b} — delete {done.name} to rerun\n")
            if summary is not None:
                passed = all(PASSED_SUBDIR in path.parts for path in ratio_txts)
                lines = done.read_text().splitlines()
                failure = lines[1].strip() if len(lines) > 1 else ""
                for path in requested:
                    summary.write(plate_mjd_fiber(path), quasar["name"], passed, failure)
            return ratio_txts

    print_quasar_header(quasar, qso_dir)
    epochs = []
    for fits_path in existing_fits(qso_dir, quasar["observations"]):
        epochs.append(reconstruct_and_plot(fits_path, z_qso, model, analysis_dir))

    if len(epochs) < 2:
        print(f"  [skip] ratios need 2 spectra, got {len(epochs)} — skipping cross-file outputs")
        return []

    ratio_txts, failure = compare_epochs(
        epochs[0], epochs[1], analysis_dir, RECON_NORM_RATIOS_DIR,
        show=SHOW_PLOT, rest_frame=rest_frame, summary=summary, quasar_name=quasar["name"],
    )
    mark_complete(done, rest_frame, failure)
    return ratio_txts


def reconstruct_individual_spectrum(fits_path, z_qso, model, rest_frame):
    """Reconstruct one epoch and save its flux / recon, unless that work is already current.

    An epoch whose emission lines match is written to <quasar>/passed-success-criteria/.
    An epoch that does not match is written to recon_norm_individual/. A file left in
    the other place by an earlier run is removed.

    Returns the txt path and whether the emission lines matched.
    """
    fits_path = Path(fits_path)
    qso_dir = fits_path.parent
    analysis_dir = qso_dir / ANALYSIS_SUBDIR
    analysis_dir.mkdir(parents=True, exist_ok=True)
    passed_dir = qso_dir / PASSED_SUBDIR
    txt = RECON_NORM_INDIVIDUAL_DIR / f"{fits_path.stem}_over_recon.txt"
    passed_txt = passed_dir / txt.name
    done = analysis_dir / f".complete_individual_{fits_path.stem}"
    kept = individual_output(rest_frame, done, txt, passed_txt)
    if kept is not None and individual_is_up_to_date(done, fits_path, txt, passed_txt, rest_frame):
        print(f"  [skip] {fits_path.name} — delete {done.name} to rerun")
        return kept, kept == passed_txt

    epoch = reconstruct_and_plot(fits_path, z_qso, model, analysis_dir)
    check = emission_line_check(epoch)
    print(format_emission_line_check(check, fits_path.name))
    print("  passed" if check["passed"] else "  did not pass")
    passed = check["passed"]
    kept = passed_txt if passed else txt
    stale = txt if passed else passed_txt
    kept.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saved {save_recon_norm_txt(epoch, kept, rest_frame)}")
    if stale.exists():
        stale.unlink()
    done.write_text(emission_marker(rest_frame, passed))
    return kept, passed


def run_quasar_individual(quasar, model, rest_frame=False, summary=None):
    """N: reconstruct every listed epoch on its own.

    Returns the txt path each epoch was written to.
    """
    z_qso = quasar["redshift"]
    qso_dir = CASE_DIR / quasar_dir(quasar["name"])
    print_quasar_header(quasar, qso_dir)
    saved = []
    for fits_path in existing_fits(qso_dir, quasar["observations"]):
        kept, passed = reconstruct_individual_spectrum(fits_path, z_qso, model, rest_frame)
        if summary is not None:
            summary.write(plate_mjd_fiber(fits_path), quasar["name"], passed, EMISSION_LINE_CHECK)
        saved.append(kept)
    return saved


_WORKER_MODEL = None


def _init_worker():
    """Load SpenderQ once in each process. Plots go to files, so use a non-interactive backend."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    global _WORKER_MODEL
    torch.set_grad_enabled(False)
    _WORKER_MODEL = SpenderQ(MODEL_NAME)


def reconstruct_one(job):
    """Pool entry: one spectrum. Returns plain values the main process can write to SUMMARY.csv."""
    fits_path = Path(job["fits"])
    kept, passed = reconstruct_individual_spectrum(
        fits_path, job["z"], _WORKER_MODEL, job["rest_frame"]
    )
    return {
        "txt": str(kept),
        "z": job["z"],
        "spectrum": plate_mjd_fiber(fits_path),
        "name": job["name"],
        "passed": passed,
    }


def individual_jobs(quasars, rest_frame):
    """One job per FITS file that is present. Missing files are reported here"""
    jobs = []
    for quasar in quasars:
        if not quasar["observations"]:
            print(f"  [skip] {quasar['name']}: no observation filenames in {CSV_PATH.name}")
            continue
        qso_dir = CASE_DIR / quasar_dir(quasar["name"])
        for fits_path in existing_fits(qso_dir, quasar["observations"]):
            jobs.append({
                "fits": str(fits_path),
                "z": quasar["redshift"],
                "name": quasar["name"],
                "rest_frame": rest_frame,
            })
    return jobs


if __name__ == "__main__":
    torch.set_grad_enabled(False)  # We are not training the model, only running inference (aka running the model forward)

    use_ratios = ask_use_ratios()
    rest_frame = ask_rest_frame()
    run_tests = ask_run_tests()
    include_absorption = ask_include_absorption() if run_tests else False
    started = time.perf_counter()
    if use_ratios:
        out_dir, csv_suffix = RECON_NORM_RATIOS_DIR, "recon_ratios_norm"
    else:
        out_dir, csv_suffix = RECON_NORM_INDIVIDUAL_DIR, "recon_norm_individual"
    out_dir.mkdir(parents=True, exist_ok=True)

    quasars = read_quasar_csv(CSV_PATH)
    print(f"Found {len(quasars)} quasar(s) in {CSV_PATH}")

    summary_entries = []
    summary = SummaryWriter(CASE_DIR / "SUMMARY.csv")
    finished = False
    try:
        if use_ratios:
            model = SpenderQ(MODEL_NAME)
            for quasar in quasars:
                if not quasar["observations"]:
                    print(f"  [skip] {quasar['name']}: no observation filenames in {CSV_PATH.name}")
                    continue
                for txt in run_quasar_ratios(quasar, model, rest_frame, summary):
                    summary_entries.append((txt, quasar["redshift"]))
        else:
            # Each process loads the model itself. The summary file is written here, after they finish.
            jobs = individual_jobs(quasars, rest_frame)
            print(f"Reconstructing {len(jobs)} spectrum(s) with {N_WORKERS} processes")
            with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as pool:
                results = list(pool.map(reconstruct_one, jobs))
            for row in results:
                summary.write(row["spectrum"], row["name"], row["passed"], EMISSION_LINE_CHECK)
                summary_entries.append((Path(row["txt"]), row["z"]))
        finished = True
    finally:
        summary.close()

    if summary_entries:
        # Column layout is the input format of the absorption search from DR16Q repository.
        save_absorption_csv(CASE_DIR / f"{CASE_DIR.resolve().name}_{csv_suffix}.csv", summary_entries)
    if run_tests and finished:
        script = Path(__file__).resolve().parent / "bin" / "passed_spectra_pdf.py"
        command = [
            sys.executable, str(script), str(CASE_DIR),
            "--mode", "ratios" if use_ratios else "individual",
        ]
        if include_absorption:
            command.append("--absorption")
        command.extend(["--analyze-seconds", f"{time.perf_counter() - started:.3f}"])
        subprocess.run(command, check=False)
