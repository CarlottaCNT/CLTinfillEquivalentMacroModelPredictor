import numpy as np

from Carlotta_funFINAL import Create_inputs, Frame_OS


def build_opensees_case(case):
    """
    Rebuild the original input variables used by Frame_OS.
    This makes the workflow close to TEST1CASE.py.
    """
    return {
        "L": float(case["L"]),
        "H": float(case["H"]),
        "Bc": float(case["Bc"]),
        "Hc": float(case["Hc"]),
        "BbFactor": float(case["Bb"]) / float(case["Bc"]),
        "HbFactor": float(case["L"]) / float(case["Hb"]),
        "CLT_thick": float(case["t_CLT"]),
        "ni": float(case["eta"]) / 100.0,
        "EleLoad": float(case["q"]),
        "rho_col": float(case["rho_c"]) / 100.0,
        "rho_beamtop": float(case["rho_t"]) / 100.0,
        "rho_beambotFactor": float(case["rho_b"]) / float(case["rho_t"]),
        "fc": -abs(float(case["fc"])),
        "Fy": float(case["fy"]),
        "n_screw_col": int(round(case["n_sc"])),
        "n_screw_beam": int(round(case["n_sb"])),
    }


def make_input_mat(case):
    """
    Equivalent strut parameters used by Frame.create_model(input_mat).
    """
    return [
        float(case["E_0"]),
        float(case["sigma_eps0"]),
        float(case["alpha"]),
    ]


def clean_force_disp(force_disp):
    """
    Remove trailing zero rows after the last converged step.
    """
    force_disp = np.asarray(force_disp, dtype=float)

    if force_disp.size == 0:
        return force_disp

    nonzero = (force_disp[:, 0] != 0.0) | (force_disp[:, 1] != 0.0)
    if not nonzero.any():
        return force_disp[:1].copy()

    last_index = np.where(nonzero)[0][-1]
    return force_disp[: last_index + 1].copy()


def OS_solution(solution, case):
    """
    Same OpenSees sequence used in TEST1CASE.py.
    """
    frame_inputs = Create_inputs()
    frame_inputs["CLTpanel"] = "no"
    frame_inputs["truss_el"] = "yes"
    frame_inputs["truss_mat"] = "altro"
    frame_inputs["Connection"] = "zeroLength"

    opensees_case = build_opensees_case(case)
    for column, value in opensees_case.items():
        frame_inputs[column] = value

    frame_inputs["Dmax"] = float(case["H"]) * 0.03
    frame_inputs["Dincr"] = 0.5

    frame = Frame_OS(frame_inputs)
    frame.clean_OS_model()
    frame.create_model(solution)
    frame.gravity_analysis()
    results = frame.push_analysis(int(case.get("case_id", 0)))

    force_disp = clean_force_disp(results[0]["ForceDisp"])
    return force_disp, results


def run_pushover(case):
    solution = make_input_mat(case)
    return OS_solution(solution, case)


def summarize_pushover(case, force_disp):
    """
    Extract the scalar quantities used by the optimizer from the pushover curve.
    """
    if len(force_disp) == 0:
        raise ValueError("Empty ForceDisp array returned by push_analysis.")

    disp = force_disp[:, 0]
    force = force_disp[:, 1]

    peak_index = int(np.argmax(force))
    disp_peak = float(disp[peak_index])
    force_peak = float(force[peak_index])

    k_0 = 0.0
    for i in range(1, len(force_disp)):
        if disp[i] != 0.0:
            k_0 = float(force[i] / disp[i])
            break

    return {
        "F_max": force_peak,
        "E_diss": float(np.trapz(force, disp)),
        "K_0": k_0,
        "drift_peak": disp_peak / float(case["H"]),
        "disp_peak": disp_peak,
        "final_disp": float(disp[-1]),
        "final_force": float(force[-1]),
        "n_curve_points": int(len(force_disp)),
        "alpha_used": float(case["alpha"]),
        "E_0_used": float(case["E_0"]),
        "sigma_eps0_used": float(case["sigma_eps0"]),
    }


def evaluate_biella(case):
    """
    Convenience wrapper used by optimize_biella_case.py.
    """
    force_disp, _ = run_pushover(case)
    return summarize_pushover(case, force_disp)
