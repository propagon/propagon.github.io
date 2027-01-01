"""Build one tutorial page per Propagon release from the example scripts.

    python3 tools/build_tutorials.py --src ../propagon          # pages from the stored outputs
    python3 tools/build_tutorials.py --src ../propagon --run --jobs 3   # run what is out of date, three at a time
    python3 tools/build_tutorials.py --src ../propagon --run --only v2-7
    python3 tools/build_docs.py

Every release of the channel model, of Propagon Link and of Propagon System has a tutorial, a large
one has several (the TUTORIALS list below says which example script goes with which release). Each script of
propagon/examples is split into steps at its comment headers ("# 1. ..."): the comment becomes
the text of the step, the code below it the code, and what the code prints the output, so the
output on the page is what the code really prints. With --run the scripts are executed step by
step and their output is stored in data/tutorials/<id>.json with a hash of the script and the
version of Propagon; scripts whose hash and version are unchanged are not run again, and the
numbers that changed are listed. It writes:

  docs/src/tutorials/<id>.html      the tutorial pages
  docs/src/tutorials/index.html     not written: the list is on docs/src/tutorials-releases.html
  docs/nav-tutorials.json           the sidebar groups, included by docs/nav.json
  notebooks/tutorials/<id>.ipynb    the same steps as a Colab notebook

What each release added comes from CHANGELOG.md, docs/link-changelog.md and
docs/system-changelog.md of the simulator repository. Names the code uses (pg.RayTracer,
L.sch_encode, ...) link to the API reference through docs/api-xref.json (tools/build_api.py).
"""
import argparse
import ast
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "src" / "tutorials"
DATA = ROOT / "data" / "tutorials"
NB = ROOT / "notebooks" / "tutorials"
EX = "https://github.com/propagon/propagon/blob/main/"
COLAB = "https://colab.research.google.com/github/propagon/propagon.github.io/blob/main/notebooks/"
CHANGELOGS = {"core": ("CHANGELOG.md", "https://github.com/propagon/propagon/blob/main/CHANGELOG.md"),
              "link": ("docs/link-changelog.md", "https://github.com/propagon/propagon/blob/main/docs/link-changelog.md"),
              "system": ("docs/system-changelog.md", "https://github.com/propagon/propagon/blob/main/docs/system-changelog.md")}

# The release that is being prepared: None until its number is set, then for example "9.4". In the list below its
# tutorials have the release NEXT.
NEXT = "9.4"

# (id, product line, release, title, scripts, docs page, live demo)
TUTORIALS = [
    ("v0-1", "core", "0.1", "Your first channel and the 3GPP calibration", ["examples/01_quickstart.py", "examples/02_calibration.py"], "quickstart", "demos/#pathloss"),
    ("v0-2", "core", "0.2", "Indoor factory", ["examples/36_indoor_factory.py"], "indoor-factory", None),
    ("v0-3", "core", "0.3", "Long drives, several carriers and a moving transmitter", ["examples/03_long_drive.py"], "segments", None),
    ("v0-4", "core", "0.4", "Sub-THz channels and gaseous absorption", ["examples/04_subthz.py"], "sub-thz", None),
    ("v0-5", "core", "0.5", "Reconfigurable intelligent surfaces", ["examples/05_ris.py"], "ris", None),
    ("v0-6", "core", "0.6", "Near field and XL-MIMO", ["examples/06_xlmimo.py"], "near-field", None),
    ("v0-7", "core", "0.7", "Release 19 and FR3 (7-24 GHz)", ["examples/07_fr3_sma.py"], "release-19", None),
    ("v0-8", "core", "0.8", "Satellites and HAPS (TR 38.811)", ["examples/08_ntn.py"], "ntn", None),
    ("v0-9", "core", "0.9", "Integrated sensing and communication", ["examples/09_isac.py"], "isac", None),
    ("v1-0", "core", "1.0", "GPU backends", ["examples/10_gpu.py"], "gpu", None),
    ("v1-1", "core", "1.1", "3D site maps", ["examples/11_site_map.py"], "site-maps", None),
    ("v1-2", "core", "1.2", "Site maps anywhere on Earth", ["examples/12_world_maps.py"], "site-maps", None),
    ("v1-3", "core", "1.3", "Parameter tables", ["examples/13_parameter_tables.py"], "parameter-tables", None),
    ("v1-4", "core", "1.4", "Spatial consistency and path generation", ["examples/14_spatial_consistency.py"], "spatial-consistency", None),
    ("v1-5", "core", "1.5", "Polarization, ground reflection and multi-frequency", ["examples/15_polarization_ground.py"], "ground-polarization", None),
    ("v1-6", "core", "1.6", "Antenna toolbox", ["examples/16_antenna_toolbox.py"], "antenna-toolbox", None),
    ("v1-7", "core", "1.7", "Tracks, layouts and channel tools", ["examples/17_tracks_layouts.py"], "layouts", None),
    ("v1-8", "core", "1.8", "Link-level models and the scenario library", ["examples/18_link_level_scenarios.py"], "link-level-models", None),
    ("v1-9", "core", "1.9", "Satellite orbits, meshes, analysis and calibrations", ["examples/19_satellites_meshes_calibration.py"], "orbits", None),
    ("v1-10", "core", "1.10", "Ray tracer", ["examples/20_ray_tracing.py"], "ray-tracing", None),
    ("v1-11", "core", "1.11", "Materials and terrain", ["examples/21_materials_terrain.py"], "terrain", None),
    ("v1-12", "core", "1.12", "Coverage and site planning", ["examples/22_coverage_site_planning.py"], "coverage", None),
    ("v1-13", "core", "1.13", "Hybrid channels", ["examples/23_hybrid_channels.py"], "hybrid", None),
    ("v1-14", "core", "1.14", "Measurement calibration", ["examples/24_measurement_calibration.py"], "measurement-calibration", None),
    ("v1-15", "core", "1.15", "Measurement-based statistical model", ["examples/25_statistical_model.py"], "statistical-model", None),
    ("v2-0", "core", "2.0", "Setup files, the command line and ns-3", ["examples/26_setup_files_and_ns3.py"], "cli", None),
    ("v2-1", "core", "2.1", "AI/ML datasets", ["examples/27_ai_datasets.py"], "ai-datasets", None),
    ("v2-2", "core", "2.2", "Differentiable channel", ["examples/28_differentiable_channel.py"], "differentiable-channel", None),
    ("v2-3", "core", "2.3", "Generative channel models", ["examples/29_generative_channels.py"], "generative-models", None),
    ("v2-4", "core", "2.4", "GPU ray tracing", ["examples/30_gpu_ray_tracing.py"], "gpu-ray-tracing", None),
    ("v2-5", "core", "2.5", "Interaction physics", ["examples/31_interaction_physics.py"], "interaction-physics", None),
    ("v2-6", "core", "2.6", "Moving scenes and Doppler", ["examples/32_moving_scenes.py"], "moving-scenes", None),
    ("v2-7", "core", "2.7", "Radio maps", ["examples/33_radio_maps.py"], "radio-maps", None),
    ("v2-8", "core", "2.8", "Gradients through the ray tracer", ["examples/34_gradients.py"], "gradients", None),
    ("v2-9", "core", "2.9", "Scene files, the 3D viewer and radar", ["examples/35_scenes_viewer_radar.py"], "scene-files", None),
    ("v2-10", "core", "2.10", "Scenario files", ["examples/37_scenario_files.py"], "scenario-files", None),
    ("v2-11", "core", "2.11", "Dataset generator", ["examples/38_dataset_generator.py"], "dataset-generator", None),
    ("v2-12", "core", "2.12", "Dataset tools", ["examples/39_dataset_tools.py"], "dataset-tools", None),
    ("v2-13", "core", "2.13", "City pipeline", ["examples/40_city_pipeline.py"], "city-pipeline", None),
    ("v2-13-1", "core", "2.13.1", "Absorbers, fast radio maps and ray-traced images", ["examples/41_sionna_gaps.py"], "images-and-fast-maps", "demos/#images"),
    ("v2-16", "core", "2.16", "WINNER II, mmMAGIC, measured cities and satellite fading", ["examples/42_more_scenarios.py"], "scenario-families", "demos/#families"),
    ("v2-17", "core", "2.17", "Editable builders and consistency at both ends", ["examples/43_builders.py"], "builders", "demos/#builders"),
    ("v2-18", "core", "2.18", "Neural radio maps", ["examples/45_neural_radio_maps.py"], "neural-radio-maps", "demos/#neuralmap"),
    ("v2-19", "core", "2.19", "Replay a drive, plot it and take it to MATLAB", ["examples/44_drive_plots_matlab.py"], "drives-plots-matlab", "demos/#replay"),
    ("v2-21", "core", "2.21", "Compare every channel model on one link", ["examples/47_every_channel_model.py"], "other-models", "demos/#allmodels"),
    ("v2-22", "core", "2.22", "Benchmarks for AI channel models", ["examples/48_benchmarks.py"], "benchmarks", "demos/#benchmark"),
    ("v2-23", "core", "2.23", "Learned calibration", ["examples/46_learned_calibration.py"], "learned-calibration", "demos/#learncal"),
    ("v2-24", "core", "2.24", "CSI compression and prediction", ["examples/46_csi_compression_prediction.py"], "csi-compression-prediction", "demos/#csiai"),
    ("v3-0", "core", "3.0", "The model hub: every trained model with its card", ["examples/49_model_hub.py"], "model-hub", "demos/#modelhub"),
    ("v3-1", "core", "3.1", "Traffic, camera, LiDAR and a dataset for every scenario", ["examples/50_multimodal.py"], "multimodal", "demos/#multimodal"),
    ("v3-2", "core", "3.2", "Results from other ray tracers", ["examples/60_interop.py"], "ray-tracer-files", "demos/#interop"),
    ("v3-3", "core", "3.3", "Channels in other link simulators", ["examples/61_link_tools.py"], "link-tools", "demos/#bridges"),
    ("v4-0", "core", "4.0", "Look inside a dataset and compare decoders", ["examples/62_inside_datasets_and_links.py"], "cross-tool-validation", "demos/#crosstool"),
    ("v4-1", "core", "4.1", "The network stack, layer 2", ["examples/63_network_stack.py"], "stack", "stack/#packet-demo"),
    ("v4-2", "core", "4.2", "Connection control", ["examples/64_connection_control.py"], "stack-connection", "stack/#connect-demo"),
    ("v4-3", "core", "4.3", "The internet and applications", ["examples/65_internet_and_applications.py"], "stack-internet", "stack/#web-demo"),
    ("v4-4", "core", "4.4", "O-RAN: xApps that steer the network", ["examples/66_oran_xapps.py"], "stack-oran", "stack/#xapp-demo"),
    ("v4-5", "core", "4.5", "Two base stations, direct links and edge servers",
     ["examples/67_two_base_stations.py", "examples/68_direct_links.py", "examples/69_edge_servers.py"], "stack-dual", "stack/#dual-demo"),
    ("v4-6", "core", "4.6", "Real programs over the simulated network", ["examples/70_real_time_emulation.py"], "stack-emulation", "stack/#pointer-demo"),
    ("v5-0", "core", "5.0", "Co-simulation with ns-3 and OMNeT++", ["examples/71_cosimulation.py"], "cosim", "stack/#vehicle-demo"),
    ("v6-0", "core", "6.0", "A twin that follows a live network", ["examples/73_live_twin.py"], "live-twin", "twin/"),
    ("v7-0", "core", "7.0", "Hardware in the loop, without the hardware", ["examples/75_hardware_in_the_loop.py"], "hardware", "demos/#chamber"),
    ("v7-1", "core", "7.1", "Solve an antenna and the objects next to a link", ["examples/80_full_wave.py"], "full-wave", "demos/#fullwave"),
    ("v7-2", "core", "7.2", "Hollow walls, coated windows and antenna panels", ["examples/81_walls_with_an_inside.py"], "full-wave-walls", "demos/#walls"),
    ("v7-3", "core", "7.3", "Antennas on cars, aircraft and masts", ["examples/82_cars_aircraft_and_masts.py"], "full-wave-platforms", "demos/#platforms"),
    ("v7-4", "core", "7.4", "A car radar sees people, bicycles and drones", ["examples/83_radar_sees_people_and_wheels.py"], "full-wave-radar", "demos/#radarscene"),
    ("v7-5", "core", "7.5", "Trees, forests and rain", ["examples/84_trees_rain_and_forests.py"], "full-wave-volumes", "demos/#trees"),
    ("v7-6", "core", "7.6", "One ray trace for a whole band", ["examples/85_one_trace_for_a_whole_band.py"], "full-wave-band", "demos/#band"),
    ("v7-7", "core", "7.7", "People in links and antennas on the body", ["examples/86_people_and_worn_antennas.py"], "full-wave-people", "demos/#people"),
    ("v8-0", "core", "8.0", "Radio on the Moon and Mars, and over real hills", ["examples/87_moon_and_mars.py"], "full-wave-planets", "demos/#moon"),
    ("link-0-1", "link", "0.1", "Modulation and OFDM", ["examples/link/01_modulation_ofdm.py"], "link-ofdm", "link/#ofdm"),
    ("link-0-2", "link", "0.2", "Channel coding", ["examples/link/02_coding.py"], "link-coding", "link/#coding"),
    ("link-0-3", "link", "0.3", "Reference signals and scrambling", ["examples/link/03_reference_signals.py"], "link-reference-signals", "link/#rs"),
    ("link-0-4", "link", "0.4", "Receivers", ["examples/link/04_receivers.py"], "link-receivers", "link/#rx"),
    ("link-1-0", "link", "1.0", "Validation against TS 38.104", ["examples/link/05_validation.py"], "link-validation", "link/#val"),
    ("link-1-1", "link", "1.1", "MIMO precoding", ["examples/link/06_precoding.py"], "link-precoding", "link/#pc"),
    ("link-1-2", "link", "1.2", "Beam management", ["examples/link/07_beam_management.py"], "link-beams", "link/#bm"),
    ("link-1-3", "link", "1.3", "Link adaptation and HARQ", ["examples/link/08_link_adaptation.py"], "link-adaptation", "link/#la"),
    ("link-1-4", "link", "1.4", "Hardware impairments", ["examples/link/09_impairments.py"], "link-impairments", "link/#hw"),
    ("link-2-0", "link", "2.0", "Link-to-system abstraction", ["examples/link/10_abstraction.py"], "link-abstraction", "link/#ab"),
    ("link-2-1", "link", "2.1", "6G waveforms", ["examples/link/11_waveforms.py"], "link-waveforms", "link/#wf"),
    ("link-2-2", "link", "2.2", "Sensing waveforms", ["examples/link/12_sensing.py"], "link-sensing", "link/#sn"),
    ("link-2-3", "link", "2.3", "Neural receivers", ["examples/link/13_neural_receiver.py"], "link-neural", "link/#nx"),
    ("link-3-0", "link", "3.0", "Satellite and RIS links", ["examples/link/14_ntn.py", "examples/link/15_ris.py"], "link-ntn", "link/#nt"),
    ("link-3-1", "link", "3.1", "The PyTorch engine", ["examples/link/16_pytorch_engine.py"], "link-pytorch", "link/#pt"),
    ("link-3-2", "link", "3.2", "More codes", ["examples/link/17_codes.py"], "link-codes", "link/#fc"),
    ("link-3-3", "link", "3.3", "Iterative receivers", ["examples/link/18_iterative.py"], "link-iterative", "link/#ir"),
    ("link-3-4", "link", "3.4", "End-to-end learning and other channels", ["examples/link/19_e2e.py"], "link-e2e", "link/#ee"),
    ("link-3-5", "link", "3.5", "Every waveform and multiple access", ["examples/link/20_waveforms_multiaccess.py"], "link-multiaccess", "link/#mc"),
    ("system-0-1", "system", "0.1", "Layouts", ["examples/system/01_layouts.py"], "system-layouts", "system/#layout-demo"),
    ("system-0-2", "system", "0.2", "Users and traffic", ["examples/system/02_users_traffic.py"], "system-traffic", "system/#traffic-demo"),
    ("system-0-3", "system", "0.3", "Scheduling and link adaptation", ["examples/system/03_scheduling.py"], "system-scheduling", "system/#scheduling-demo"),
    ("system-0-4", "system", "0.4", "KPIs", ["examples/system/04_kpis.py"], "system-kpis", "system/#kpi-demo"),
    ("system-1-0", "system", "1.0", "Calibration against IMT-2020", ["examples/system/05_calibration.py"], "system-calibration", "system/#calibration-demo"),
    ("system-1-1", "system", "1.1", "Mobility and handover", ["examples/system/06_mobility.py"], "system-mobility", "system/#mobility-demo"),
    ("system-1-2", "system", "1.2", "Multi-user MIMO and cell-free", ["examples/system/07_mimo.py"], "system-mimo", "system/#mimo-demo"),
    ("system-1-3", "system", "1.3", "Duplex and cross-link interference", ["examples/system/08_duplex.py"], "system-duplex", "system/#duplex-demo"),
    ("system-2-0", "system", "2.0", "ISAC and satellite networks", ["examples/system/09_sensing.py", "examples/system/10_satellite.py"], "system-ntn-isac", "system/#sensing-demo"),
    ("system-2-1", "system", "2.1", "Energy savings and AI beam management", ["examples/system/11_energy.py", "examples/system/12_ai_ran.py"], "system-energy", "system/#energy-demo"),
    ("system-2-2", "system", "2.2", "Scale", ["examples/system/13_scale.py"], "system-scale", "system/#scale-demo"),
    ("system-2-3", "system", "2.3", "Radio digital twin", ["examples/system/14_twin.py"], "system-twin", "system/#twin-demo"),
    ("system-3-0", "system", "3.0", "6G evaluation and ns-3", ["examples/system/15_imt2030.py", "examples/system/16_ns3.py"], "system-imt2030", "system/#imt2030-demo"),
    ("system-3-1", "system", "3.1", "GPU and ray-traced networks", ["examples/system/17_gpu_rt.py"], "system-gpu-rt", "system/#rtnet-demo"),
    ("system-3-2", "system", "3.2", "Network planning and more RAN", ["examples/system/18_planning_ran.py"], "system-ran", "system/#ppp-demo"),
    ("v9-0", "core", "9.0", "Evaluate a radio technology for 6G", ["examples/90_imt2030_evaluation.py"], "imt2030", "system/#imt2030-toolkit"),
    ("v9-2", "core", "9.2", "Farm land with trees, hedges and houses", ["examples/88_farm_land.py"], "full-wave-planets", None),
    ("studies", "core", NEXT, "Ready-made studies, and one of your own", ["examples/96_ready_made_studies.py"], "studies", None),
    ("own-models", "core", NEXT, "A channel model of your own", ["examples/92_your_own_channel_model.py"], "own-models", None),
    ("error-bars", "core", NEXT, "Error bars: how sure is a number?", ["examples/89_error_bars.py"], "error-bars", None),
    ("short-links", "core", NEXT, "Short links inside buildings and in the streets", ["examples/95_short_links.py"], "other-models", None),
    ("whole-town", "core", NEXT, "A whole town: trees, several bounces, waves over the roofs", ["examples/99_whole_town.py"], "whole-towns", None),
    ("sixg-study", "core", NEXT, "The draft of 3GPP's 6G radio study", ["examples/94_sixg_study.py"], "imt2030", None),
    ("mars-and-moon", "core", NEXT, "Links from Mars and the Moon to the Earth", ["examples/93_mars_and_moon_links.py"], "mars-and-moon", "worlds/"),
    ("underground", "core", NEXT, "Tunnels, lava tubes and calls through rock", ["examples/97_underground.py"], "underground", "underground/"),
    ("sea", "core", NEXT, "Under water and over the sea", ["examples/98_under_and_over_the_sea.py"], "under-water", "sea/"),
    ("satellites-over-cities", "core", NEXT, "Satellites over a real place", ["examples/91_satellites_over_cities.py"], "satellites-over-cities", "satellites/"),
]
# A release with several tutorials: which points of its changelog belong to which of them
POINTS = {
    "studies": r"propagon\.studies", "own-models": r"propagon\.models", "error-bars": r"error bars|error_bars|_interval|intervals\(\)",
    "short-links": r"itu\.p1238", "whole-town": r"behind many buildings", "sixg-study": r"TR 38\.760-1|sense drones|background_drop",
    "mars-and-moon": r"Mars|Moon|[Ll]unar|planets\.|mars_|Apollo|Von Karman|Constellation\.dilution", "underground": r"propagon\.underground|underground\.(Earth|places)",
    "sea": r"propagon\.ocean|ocean\.|at sea", "satellites-over-cities": r"propagon\.atlas\.sky|library `sat-1`",
}
# command-line options the tutorial runs a script with (the long studies have a shorter --quick form)
ARGV = {f"examples/system/{n}.py": ["--quick"] for n in (
    "06_mobility", "07_mimo", "08_duplex", "09_sensing", "10_satellite", "11_energy", "12_ai_ran", "13_scale",
    "14_twin", "15_imt2030", "17_gpu_rt", "18_planning_ran")}
LINE = {"core": ("Tutorials: channel model", "v"), "link": ("Tutorials: Propagon Link", "Link "),
        "system": ("Tutorials: Propagon System", "System ")}
MAX_OUT_LINES = 60


def esc(s):
    return html.escape(s, quote=False)


# ---------------------------------------------------------------- splitting a script into steps

def split_script(text):
    """(docstring, [(title, prose, code)]) of an example script."""
    tree = ast.parse(text)
    doc = ast.get_docstring(tree) or ""
    lines = text.splitlines()
    start = 0
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], "value", None), ast.Constant):
        start = tree.body[0].end_lineno
    body = lines[start:]
    # top-level statement start lines (0-based, relative to body), to never split inside a statement
    stmt_starts = {n.lineno - 1 - start for n in tree.body}
    steps, cur_title, cur_prose, cur = [], "Set up", "", []
    i = 0
    while i < len(body):
        line = body[i]
        prev_blank = i == 0 or not body[i - 1].strip()
        if line.startswith("#") and not line.startswith("#!") and prev_blank:
            j = i
            block = []
            while j < len(body) and body[j].startswith("#"):
                block.append(body[j].lstrip("#").strip())
                j += 1
            nxt = j
            if nxt < len(body) and body[nxt].strip() and (nxt in stmt_starts or any(s >= nxt for s in stmt_starts if s == nxt)):
                if any(x.strip() for x in cur):
                    steps.append((cur_title, cur_prose, "\n".join(cur).strip("\n")))
                cur_title, cur_prose = title_and_text(block)
                cur = []
                i = j
                continue
        cur.append(line)
        i += 1
    if any(x.strip() for x in cur):
        steps.append((cur_title, cur_prose, "\n".join(cur).strip("\n")))
    if len(steps) <= 2:
        steps = split_groups(steps, doc, tree, start)
    return doc, steps


def split_groups(steps, doc, tree, start):
    """Scripts without step comments: the imports, then one step per blank-line-separated group of
    top-level statements. When the docstring has one bullet per group, the bullets are the text."""
    out = []
    for title, prose, code in steps:
        lines = code.splitlines()
        groups, cur = [], []
        for i, ln in enumerate(lines):
            if not ln.strip() and cur and i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith((" ", ")", "]", "}")):
                groups.append(cur)
                cur = []
                continue
            cur.append(ln)
        if cur:
            groups.append(cur)
        imports = []
        while groups and all(re.match(r"(import |from |os\.environ|sys\.path|\s*$|#|\s+\S|\S.*\)$)", x) for x in groups[0]) \
                and re.match(r"(import |from |os\.environ|sys\.path)", next(x for x in groups[0] if x.strip())):
            imports += groups.pop(0) + [""]
        merged = []
        for g in groups:                      # tiny groups join the next one
            if merged and len([x for x in merged[-1] if x.strip()]) < 3:
                merged[-1] = merged[-1] + [""] + g
            else:
                merged.append(g)
        if imports and title == "Set up":
            out.append(("Set up", prose, "\n".join(imports).strip("\n")))
        elif imports and merged:
            merged[0] = imports + merged[0]
        if title != "Set up":
            out.append((title, prose, "\n".join(sum(([""] + g for g in merged), [])).strip("\n")))
            continue
        bullets = [" ".join(b.split()) for b in re.split(r"\n\s*[*-] ", "\n" + doc)[1:]]
        bullets = [re.split(r"\n\s*\n", b)[0] for b in bullets]
        for k, g in enumerate(merged):
            first = next((x for x in g if x.strip() and not x.lstrip().startswith("#")), "")
            pm = re.match(r'\s*print\(f?["\'](?:\\n)*(\d+[.)] [^"\']+)', first)
            dm = re.match(r"(?:def|class) (\w+)", first)
            if pm:                            # the step prints its own numbered heading
                t, pr = title_of(pm.group(1))
            elif dm:
                t, pr = f"Helper: {dm.group(1)}", ""
            elif first.startswith(("os.environ", "quick = ")) or "sys.argv" in first:
                t, pr = "Settings", ""
            elif first.startswith('if __name__ == "__main__"'):
                t, pr = "Run it", ""
            elif len(bullets) == len(merged):
                t, pr = title_of(bullets[k])
                if not pr:
                    pr = bullets[k] if len(bullets[k]) > len(t) + 5 else ""
            else:
                t, pr = f"Step {k + 1}", ""
            out.append((t, pr, "\n".join(g).strip("\n")))
    return out


def title_and_text(block):
    """Title and text of a step comment. A numbered first line that ends where the next word still had room is the
    whole title, and the text begins on the second line."""
    first, *rest = block
    if rest and re.match(r"\d+[.)] ", first) and rest[0][:1].isupper() and len(first) + len(rest[0].split()[0]) < 70:
        title, text = title_of(first)
        return title, " ".join([text, *rest]).strip()
    return title_of(" ".join(block))


def title_of(text):
    t = re.sub(r"\s*[-=~*#]{3,}\s*", " ", text)          # banner rules such as "--- LEO pass ---"
    t = re.sub(r"(^|\s)#+(\s|$)", " ", t).strip()
    t = re.sub(r"^(?:step\s*)?\d+[.)]?\s*[:.-]?\s*", "", t, flags=re.I)
    t = t[0].upper() + t[1:] if t else t
    if ": " in t and len(t.split(": ", 1)[0]) <= 70:
        a, b = t.split(": ", 1)
        return a.rstrip("."), (b[0].upper() + b[1:]).rstrip() + ("" if b.rstrip().endswith((".", ")", "?")) else ".")
    if len(t) <= 90:
        return t.rstrip("."), ""
    m = re.match(r"(.{20,90}?[.;])\s+(.*)", t)
    if m:
        return m.group(1).rstrip(".;"), m.group(2)
    return t[:80].rsplit(" ", 1)[0], t


# ---------------------------------------------------------------- running

RUNNER = r'''
import contextlib as _tut_cl, io as _tut_io, json as _tut_json, sys as _tut_sys, time as _tut_time, warnings as _tut_w
_tut_w.filterwarnings("ignore")
_tut_cells = _tut_json.load(open(_tut_sys.argv[1]))
_tut_out_file = _tut_sys.argv[2]
__file__ = _tut_cells["file"]
_tut_sys.argv = [_tut_cells["file"]] + _tut_cells["argv"]
_tut_out = []
for _tut_code in _tut_cells["cells"]:
    _tut_buf = _tut_io.StringIO()
    _tut_t = _tut_time.time()
    _tut_err = None
    with _tut_cl.redirect_stdout(_tut_buf):
        try:
            # run in this __main__ module, so that multiprocessing finds the script's functions
            exec(compile(_tut_code, _tut_cells["file"], "exec"), globals())
        except SystemExit as _tut_e:
            if _tut_e.code not in (0, None):
                _tut_err = f"SystemExit: {_tut_e.code}"
            else:
                _tut_err = "exit"
        except Exception as _tut_e:
            _tut_err = f"{type(_tut_e).__name__}: {_tut_e}"
    _tut_out.append({"out": _tut_buf.getvalue(), "secs": round(_tut_time.time() - _tut_t, 1), "error": _tut_err})
    if _tut_err:
        if _tut_err == "exit":
            _tut_out[-1]["error"] = None
            _tut_out[-1]["exited"] = True
        break
import propagon as _tut_pg
_tut_json.dump({"cells": _tut_out, "propagon": _tut_pg.__version__}, open(_tut_out_file, "w"))
'''


def run_script(path, steps, src, argv, shared=False):
    """Run the steps of one script in a fresh process, in a copy of the repository layout: the
    script, docs/ (copied, so result files it writes stay out of the checkout) and tests/ (linked)."""
    import shutil
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "repo"
        (root / path).parent.mkdir(parents=True)
        shutil.copy(src / path, root / path)
        shutil.copytree(src / "docs", root / "docs")
        os.symlink(src / "tests", root / "tests")
        cin, cout = Path(d) / "in.json", Path(d) / "out.json"
        runner = Path(d) / "runner.py"
        runner.write_text(RUNNER)
        cin.write_text(json.dumps({"file": str(root / path), "argv": argv, "cells": [c for _, _, c in steps]}))
        # the code of this checkout, and not a Propagon that is installed on the computer
        code = os.pathsep.join(filter(None, (str(src.resolve()), os.environ.get("PYTHONPATH"))))
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0", PYTHONPATH=code, **(dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1") if shared else {}))
        subprocess.run([sys.executable, str(runner), str(cin), str(cout)], cwd=root, env=env, check=True, timeout=7200)
        return json.loads(cout.read_text())


def key_of(path, text):
    """The hash of a script and the file with its output."""
    return hashlib.sha256((text + json.dumps(ARGV.get(path, []))).encode()).hexdigest()[:16], DATA / (path.replace("/", "__").replace(".py", ".json"))


TIMES = re.compile(r"\d+(\.\d+)?( ?(s|ms|min|minutes|seconds)\b| times as fast)")
FOLDER = re.compile(r"/tmp/[\w.-]+")


def keep_folders(old, new):
    """The new output with the old line wherever only the name of a temporary folder differs."""
    a, b = old.split("\n"), new.split("\n")
    return "\n".join(x if FOLDER.sub("", x) == FOLDER.sub("", y) else y for x, y in zip(a, b)) if len(a) == len(b) else new


def keep_times(old, new):
    """The new output with the old line wherever only a run time differs (a latency or the time of a packet is a result)."""
    a, b = old.split("\n"), new.split("\n")
    if len(a) != len(b):
        return new
    plain = lambda t: re.sub(" +", " ", TIMES.sub("T", FOLDER.sub("", t)))  # noqa: E731
    return "\n".join(x if x != y and plain(x) == plain(y)
                     and not re.search("latency|packet", x) else y for x, y in zip(a, b))


def run_all(todo, src, force, jobs):
    """Run the scripts whose output is missing, or comes from other code or another version of Propagon."""
    from concurrent.futures import ThreadPoolExecutor
    version = re.search(r'__version__ = "([^"]+)"', (src / "propagon/__init__.py").read_text()).group(1)

    def one(job):
        _, path = job
        text = (src / path).read_text()
        h, store = key_of(path, text)
        old = json.loads(store.read_text()) if store.exists() else None
        if not force and old and old.get("hash") == h and old.get("propagon") == version:
            return
        r = dict(run_script(path, split_script(text)[1], src, ARGV.get(path, []), jobs > 1), hash=h, script=path)
        if r["propagon"] != version:
            sys.exit(f"{path} ran with Propagon {r['propagon']}, not with {version}")
        err = [c for c in r["cells"] if c.get("error")]
        if err:                                      # keep the stored output
            print(f"FAILED   {path}: {err[0]['error']}", flush=True)
            return
        if old and len(old["cells"]) == len(r["cells"]):
            for u, v in zip(old["cells"], r["cells"]):
                v["out"] = keep_folders(u["out"], v["out"])
        if jobs > 1 and old and len(old["cells"]) == len(r["cells"]):      # scripts that share the computer take longer: keep the run times
            for u, v in zip(old["cells"], r["cells"]):
                v["secs"], v["out"] = u["secs"], keep_times(u["out"], v["out"])
        store.write_text(json.dumps(r, indent=1) + "\n")
        changed = [(x, y) for u, v in zip(old["cells"], r["cells"]) for x, y in zip(u["out"].splitlines(), v["out"].splitlines()) if x != y] if old else []
        print(f"{'changed ' if changed else 'the same'} {path} ({(old or {}).get('propagon')} to {version}, {sum(c['secs'] for c in r['cells']):.0f} s)", flush=True)
        for x, y in changed:
            print(f"    - {x}\n    + {y}", flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, todo))


# ---------------------------------------------------------------- page parts

def md_inline(s):
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def changelog(src, line, release, points=None):
    """The bullets of a release in its changelog, as HTML, and the heading's anchor text. `points` is a pattern that picks
    some of them. The points under a point go with it."""
    f, _ = CHANGELOGS[line]
    text = (src / f).read_text()
    pre = {"core": "", "link": "Link ", "system": "System "}[line]
    pat = re.compile(re.escape(pre + release) + r"(?:\.0)?(?: |$)" if release else "Unreleased")
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, sec = block.partition("\n")
        # a release of several parts has a line like "Layer 2 (4.1):" before each of them
        parts = re.split(r"^(\S.*) \((\d+\.\d+)\):$", sec, flags=re.M)[1:]
        mine = [f"{name}.\n" + what.strip().split("\n\n")[0] for name, n, what in zip(parts[::3], parts[1::3], parts[2::3])
                if n == release]
        if mine or pat.match(head):
            sec = mine[0] if mine else sec
            break
    else:
        return "", ""
    items, cur = [], None                            # each item: [its lines, [the lines of a point under it], ...]
    paras = []
    for ln in re.split(r"^Known limits", sec, flags=re.M)[0].splitlines():
        if re.match(r"^\s*[-*] ", ln):
            cur = [re.sub(r"^\s*[-*] ", "", ln).strip()]
            if ln.startswith(" ") and items:
                items[-1].append(cur)
            else:
                items.append([cur])
        elif ln.strip() and cur is not None and ln.startswith(" "):
            cur.append(ln.strip())
        elif ln.strip() and not ln.startswith("#"):
            cur = None
            paras.append(ln.strip())
    if points:
        items = [x for x in items if re.search(points, " ".join(x[0]))]
        items.sort(key=lambda x: x[0][0].startswith(("Fixed", "Corrected")))         # what is new comes first
        paras = []
    out = []
    if paras:
        out.append("<p>" + md_inline(" ".join(paras)) + "</p>")
    if items:
        shown = items[:10]

        def li(x, *under):
            return f"<li>{md_inline(' '.join(x))}" + ("<ul>" + "".join(li(u) for u in under) + "</ul>" if under else "") + "</li>"
        out.append("<ul>" + "".join(li(*x) for x in shown) + "</ul>")
        if len(items) > len(shown):
            more = len(items) - len(shown)
            out.append(f"<p>And {more} more change{'s' * (more > 1)} in the release notes.</p>")
    return "\n".join(out), head.strip()


def api_links(code_all, xref):
    """Names of the Propagon API the code uses, in order of first use, with their API pages."""
    aliases = {}
    found = []
    try:
        tree = ast.parse(code_all)
    except SyntaxError:
        return []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("propagon"):
                    aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("propagon"):
            for a in n.names:
                aliases[a.asname or a.name] = f"{n.module}.{a.name}"

    def chain(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
            return list(reversed(parts))
        return None

    seen = set()
    nodes = sorted([n for n in ast.walk(tree) if isinstance(n, (ast.Attribute, ast.Name))],
                   key=lambda n: (n.lineno, n.col_offset))
    for n in nodes:
        c = chain(n)
        if not c or c[0] not in aliases:
            continue
        base = aliases[c[0]]
        for k in range(len(c), 0, -1):
            fq = ".".join([base] + c[1:k])
            if fq in xref:
                label = ".".join(c[:k])
                if xref[fq] not in seen and not (k == 1 and fq.count(".") == 0):
                    seen.add(xref[fq])
                    found.append((label, xref[fq]))
                break
    return found


def page(t, src, xref, results, docs_titles):
    tid, line, release, title, scripts, docs_slug, demo = t
    label = LINE[line][1] + release if release else "Next release"
    parts = []
    intro_done = False
    all_code = []
    total = 0.0
    torch_needed = False
    for si, path in enumerate(scripts):
        text = (src / path).read_text()
        doc, steps = split_script(text)
        res = results.get(path)
        paras = [p.strip() for p in re.split(r"\n\s*\n", doc) if p.strip()]
        if "import torch" in text or "torch" in re.findall(r'"(torch)"', text):
            torch_needed = torch_needed or "import torch" in text
        if not intro_done:
            if paras:
                lead = " ".join(paras[0].split())
                lead = re.sub(r"^(.*?)\s*\((?:v?\d[\d.]*|Link [\d.]+|System [\d.]+)\)\s*:\s*", r"\1: ", lead)
                parts.append(f'<p class="lead-s">{md_inline(rst(lead))}</p>')
                parts.extend(paragraph(p) for p in paras[1:])
            intro_done = True
            parts.append("{{SETUP}}")
            parts.append("{{RELEASE}}")
        elif paras:
            parts.append(f'<h2 id="part-{si + 1}">Part {si + 1}: {esc(re.sub(r"[.:].*$", "", paras[0].split(chr(10))[0]))}</h2>')
            parts.append(f"<p>{md_inline(rst(' '.join(paras[0].split())))}</p>")
        for k, (st_title, prose, code) in enumerate(steps):
            sid = f"s{si + 1}-{k + 1}" if len(scripts) > 1 else f"step-{k + 1}"
            num = f"{k + 1}. " if k else ""
            heading = "Set up" if (k == 0 and st_title == "Set up") else st_title
            parts.append(f'<h2 id="{sid}">{esc(num + heading)}</h2>')
            if prose:
                parts.append(f"<p>{md_inline(rst(prose))}</p>")
            elif k == 0 and heading == "Set up":
                parts.append("<p>Import Propagon and make what the later steps share.</p>")
            parts.append(f'<pre><code class="language-python">{esc(code)}</code></pre>')
            all_code.append(code)
            if res and k == len(res["cells"]) and res["cells"] and res["cells"][-1].get("exited"):
                parts.append('<p class="tut-note">The script stops before this step when run without its '
                             'optional settings (see its docstring), so this page shows the code without output.</p>')
            if res and k < len(res["cells"]):
                c = res["cells"][k]
                total += c["secs"]
                o = c["out"].strip("\n")
                if c.get("error"):
                    raise SystemExit(f"{tid}: {path} step {k + 1} failed when run: {c['error']}")
                if o:
                    ol = o.splitlines()
                    if len(ol) > MAX_OUT_LINES:
                        ol = ol[:MAX_OUT_LINES] + [f"... ({len(o.splitlines()) - MAX_OUT_LINES} more lines)"]
                    parts.append(f'<pre class="out">{esc(chr(10).join(ol))}</pre>')
    links = api_links("\n".join(all_code), xref)
    ver = None
    for path in scripts:
        if results.get(path):
            ver = results[path]["propagon"]
    rel_html, heading = changelog(src, line, release, POINTS.get(tid))
    setup = ['<div class="callout"><b>Before you start</b>']
    need = "propagon[torch]" if torch_needed else "propagon[interop]" if line == "core" and release in ("3.2", "3.3") else "propagon"
    setup.append(f"<pre><code class=\"language-shell\">pip install -U {need}</code></pre>")
    bits = []
    if total:
        bits.append(f"The code below ran in {fmt_secs(total)} on a 4-core CPU without a GPU")
    if ver:
        bits.append(f"with Propagon {ver}; every output on this page is what it printed")
    if bits:
        setup.append("<p>" + ", ".join(bits) + ".</p>")
    if torch_needed:
        setup.append("<p>This tutorial needs PyTorch (CPU is enough; a GPU makes it faster).</p>")
    quick = [p for p in scripts if "--quick" in ARGV.get(p, [])]
    if quick:
        setup.append(f'<p>The outputs below come from <code>python {quick[0]} --quick</code>, the short form of the study; '
                     "without <code>--quick</code> it runs the full study, with the numbers of the guide.</p>")
    if any('"tests" / "data"' in (src / p).read_text() for p in scripts):
        setup.append('<p>The script reads a map in <code>tests/data</code> of the repository: run it from a clone, '
                     '<code>git clone https://github.com/propagon/propagon</code>.</p>')
    setup.append("</div>")
    body = "\n".join(parts)
    body = body.replace("{{SETUP}}", "\n".join(setup))
    if rel_html:
        name = esc(label if release else "the next release") + (" added to this" if tid in POINTS else " added")
        body = body.replace("{{RELEASE}}", f'<h2 id="release">What {name}</h2>\n{rel_html}\n'
                                           f'<p>From the <a href="{CHANGELOGS[line][1]}">release notes</a>.</p>')
    else:
        body = body.replace("{{RELEASE}}", "")
    nxt = ['<h2 id="next">Where to go next</h2>', "<ul>"]
    nxt.append(f'<li>The guide: <a href="{{{{docs}}}}{docs_slug}/">{esc(docs_titles.get(docs_slug, docs_slug))}</a></li>')
    if demo:
        nxt.append(f'<li>Try it in your browser: <a href="{{{{root}}}}{demo}">live demo</a></li>')
    for path in scripts:
        nxt.append(f'<li>The whole script: <a href="{EX}{path}"><code>{path}</code></a></li>')
    nxt.append(f'<li>Run it in the cloud: <a class="colab" href="{COLAB}tutorials/{tid}.ipynb">{{{{colab-icon}}}}Open in Colab</a></li>')
    nxt.append("</ul>")
    if links:
        nxt.append('<h2 id="api">API used in this tutorial</h2>')
        nxt.append('<p class="api-used">' + " ".join(f'<a href="{{{{docs}}}}{u}"><code>{esc(lbl)}</code></a>' for lbl, u in links) + "</p>")
    return body + "\n" + "\n".join(nxt) + "\n", label, ver, total


def paragraph(p):
    """One paragraph of an example's docstring; lines that start with "1. ", "2. " ... become a list."""
    items = re.split(r"^\d+\. ", p, flags=re.M)
    if len(items) < 3 or items[0].strip():
        return f"<p>{md_inline(rst(' '.join(p.split())))}</p>"
    return "<ol>" + "".join(f"<li>{md_inline(rst(' '.join(x.split())))}</li>" for x in items[1:]) + "</ol>"


def rst(s):
    """Example docstrings use RST-ish ``code``; show it as markdown code."""
    return s.replace("``", "`")


def fmt_secs(s):
    if s < 1:
        return "under a second"
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def notebook(t, src, steps_by_script):
    tid, line, release, title, scripts, docs_slug, demo = t
    label = LINE[line][1] + release if release else "Next release"
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)})

    md(f"# {label}: {title}\n\n"
       f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}tutorials/{tid}.ipynb)\n\n"
       f"The tutorial with the expected output of every step: https://propagon.github.io/docs/tutorials/{tid}/")
    torch_needed = any("import torch" in (src / p).read_text() for p in scripts)
    code("%pip install -q -U " + ("propagon[torch]" if torch_needed else "propagon[interop]" if tid in ("v3-2", "v3-3") else "propagon"))
    for path in scripts:
        doc, steps = steps_by_script[path]
        if doc:
            md(rst(doc))
        for k, (st_title, prose, c) in enumerate(steps):
            md(f"## {k + 1}. {st_title}" + (f"\n{rst(prose)}" if prose else ""))
            code(c)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}, "colab": {"provenance": []}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(ROOT.parent / "propagon"))
    ap.add_argument("--run", action="store_true", help="run scripts whose code or Propagon version changed since their stored output")
    ap.add_argument("--jobs", type=int, default=1, help="scripts to run at the same time")
    ap.add_argument("--force", action="store_true", help="with --run: run every selected script again")
    ap.add_argument("--only", help="ids starting with this, or with one of several separated by commas (with --run)")
    ap.add_argument("--skip", default="", help="comma-separated ids not to run (with --run)")
    a = ap.parse_args()
    src = Path(a.src).resolve()
    xref_f = DOCS / "api-xref.json"
    xref = json.loads(xref_f.read_text()) if xref_f.exists() else {}
    docs_titles = {}
    nav = json.loads((DOCS / "nav.json").read_text())
    for g in nav["groups"]:
        for p in g.get("pages", []):
            if "slug" in p:
                docs_titles[p["slug"]] = p.get("short", p["title"])
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    NB.mkdir(parents=True, exist_ok=True)
    if a.run:
        run_all([(t[0], p) for t in TUTORIALS for p in t[4] if (not a.only or t[0].startswith(tuple(a.only.split(",")))) and t[0] not in a.skip.split(",")],
                src, a.force, a.jobs)
    groups = {k: [] for k in LINE}
    index_rows = {k: [] for k in LINE}
    missing = []
    for t in TUTORIALS:
        tid, line, release, title, scripts, docs_slug, demo = t
        results = {}
        steps_by_script = {}
        for path in scripts:
            text = (src / path).read_text()
            doc, steps = split_script(text)
            steps_by_script[path] = (doc, steps)
            h, store = key_of(path, text)
            old = json.loads(store.read_text()) if store.exists() else None
            if old and old.get("hash") == h:
                results[path] = old
            else:
                missing.append(path)
        body, label, ver, total = page(t, src, xref, results, docs_titles)
        (OUT / f"{tid}.html").write_text(body)
        (NB / f"{tid}.ipynb").write_text(json.dumps(notebook(t, src, steps_by_script), indent=1, ensure_ascii=False) + "\n")
        full = f"{label} · {title}"
        groups[line].append({"slug": f"tutorials/{tid}", "title": full, "short": f"{label} · {title}",
                             "desc": f"Step-by-step tutorial for {label}: {title.lower()}.",
                             "colab": f"tutorials/{tid}", "edit": "tools/build_tutorials.py"})
        index_rows[line].append((tid, label, title, docs_slug, total))
    # the list of all of them
    rows = ['<p class="lead-s">One tutorial for every release: the code of the release\'s example script, step by step, '
            'with the output it prints. Each one also opens as a notebook in Google Colab.</p>',
            '<p>The hand-written notebooks on <a href="{{docs}}tutorials/">Tutorials</a> explain the basics with plots; '
            'these follow the releases one by one.</p>']
    for line, (gt, _) in LINE.items():
        rows.append(f'<h2 id="{line}">{esc(gt.split(": ")[1])}</h2>\n<table><thead><tr><th>Release</th><th>Tutorial</th><th>Guide</th><th>Run time</th></tr></thead><tbody>')
        for tid, label, title, docs_slug, total in index_rows[line]:
            rows.append(f'<tr><td>{esc(label)}</td><td><a href="{{{{docs}}}}tutorials/{tid}/">{esc(title)}</a></td>'
                        f'<td><a href="{{{{docs}}}}{docs_slug}/">{esc(docs_titles.get(docs_slug, docs_slug))}</a></td>'
                        f'<td>{fmt_secs(total) if total else ""}</td></tr>')
        rows.append("</tbody></table>")
    (DOCS / "src" / "tutorials-releases.html").write_text("\n".join(rows) + "\n")
    nav_groups = []
    for line, (gt, _) in LINE.items():
        pages = groups[line]
        if line == "core":
            pages = [{"slug": "tutorials-releases", "title": "Tutorials for every release", "short": "All release tutorials",
                      "desc": "One step-by-step tutorial per release of Propagon, Propagon Link and Propagon System.",
                      "edit": "tools/build_tutorials.py"}] + pages
        nav_groups.append({"title": gt, "collapsed": True, "pages": pages})
    (DOCS / "nav-tutorials.json").write_text(json.dumps({"_about": "Written by tools/build_tutorials.py; included by docs/nav.json.",
                                                         "groups": nav_groups}, indent=1, ensure_ascii=False) + "\n")
    print(f"tutorials: {len(TUTORIALS)} pages" + (f"; no stored output for {len(missing)} scripts: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
