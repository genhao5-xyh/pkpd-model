import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import random
import matplotlib

# Font configuration
matplotlib.rcParams["font.family"] = ["DejaVu Sans", "Arial", "sans-serif"]
matplotlib.rcParams['axes.unicode_minus'] = False

# Page configuration
st.set_page_config(
    page_title="PKPD Model Simulator",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and introduction
st.title("PKPD Model for mRNA Drug Distribution in Hypoxic Liver Tumors")
st.markdown("""
This interactive tool simulates the pharmacokinetics and pharmacodynamics of mRNA drugs 
under different hypoxic conditions in liver tumors. Adjust parameters in the sidebar to 
predict drug concentration, mRNA levels, and protein expression in different tissue regions.
""")

# Sidebar for parameter input
with st.sidebar:
    st.header("Model Parameters")

    # Organize parameters with expanders
    with st.expander("Pharmacokinetic Parameters", expanded=True):
        CL = st.number_input("Clearance (L/h)", min_value=0.0, value=1.0, step=0.1,
                             help="Rate at which the drug is cleared from the body")
        Vc = st.number_input("Central compartment volume (L)", min_value=0.0, value=10.0, step=1.0,
                             help="Volume of the central compartment")
        k_uptake = st.number_input("Cellular uptake efficiency of mRNA (1/h)", min_value=0.0, value=0.5, step=0.1,
                                   help="Efficiency of mRNA uptake by cells")
        k12 = st.number_input("Central to peripheral rate constant (1/h)", min_value=0.0, value=0.9, step=0.1,
                              help="Rate constant for drug transfer from central to peripheral compartment")
        k21 = st.number_input("Peripheral to central rate constant (1/h)", min_value=0.0, value=0.01, step=0.01,
                              help="Rate constant for drug transfer from peripheral to central compartment")

    with st.expander("Inter-compartmental Transfer Parameters"):
        use_random = st.checkbox("Use random parameters", value=True,
                                 help="Generate parameters randomly within specified ranges")

        if use_random:
            st.info("Parameters will be randomly generated within these ranges:")
            st.write("k13: 0.087-0.117, k31: 0.009-0.015")
            st.write("k14: 0.047-0.069, k41: 0.019-0.031")
            st.write("k15: 0.013-0.025, k51: 0.033-0.051")

            # Generate random values
            k13 = random.uniform(0.087, 0.117)
            k31 = random.uniform(0.009, 0.015)
            k14 = random.uniform(0.047, 0.069)
            k41 = random.uniform(0.019, 0.031)
            k15 = random.uniform(0.013, 0.025)
            k51 = random.uniform(0.033, 0.051)
        else:
            k13 = st.number_input("Central to Liver A1 rate constant (1/h)", min_value=0.0, value=0.1, step=0.01)
            k31 = st.number_input("Elimination rate constant from Liver A1 (1/h)", min_value=0.0, value=0.012,
                                  step=0.001)
            k14 = st.number_input("Central to Liver A2 rate constant (1/h)", min_value=0.0, value=0.058, step=0.01)
            k41 = st.number_input("Elimination rate constant from Liver A2 (1/h)", min_value=0.0, value=0.025,
                                  step=0.001)
            k15 = st.number_input("Central to Liver A3 rate constant (1/h)", min_value=0.0, value=0.019, step=0.01)
            k51 = st.number_input("Elimination rate constant from Liver A3 (1/h)", min_value=0.0, value=0.042,
                                  step=0.001)

    with st.expander("Volume Parameters"):
        V_L = st.number_input("Peripheral compartment volume (L)", min_value=0.0, value=20.0, step=1.0)
        V_K = st.number_input("Kidney compartment volume (L)", min_value=0.0, value=5.0, step=1.0)
        V_A1 = st.number_input("Liver A1 volume (L)", min_value=0.0, value=5.0, step=1.0)
        V_A2 = st.number_input("Liver A2 volume (L)", min_value=0.0, value=3.0, step=1.0)
        V_A3 = st.number_input("Liver A3 volume (L)", min_value=0.0, value=2.0, step=1.0)

    with st.expander("mRNA and Protein Parameters"):
        t_half_mRNA = st.number_input("mRNA half-life (h)", min_value=0.0, value=4.5, step=0.5)
        k_deg_mRNA = np.log(2) / t_half_mRNA

        k_protein = st.number_input("Protein production rate constant (1/h)", min_value=0.0, value=0.2, step=0.05)
        t_half_protein = st.number_input("Protein half-life (h)", min_value=0.0, value=24.0, step=1.0)
        k_deg_protein = np.log(2) / t_half_protein

    with st.expander("Dosing and Simulation Parameters"):
        dose = st.number_input("Dose (mg)", min_value=0.0, value=100.0, step=10.0)
        t_end = st.number_input("Simulation end time (h)", min_value=0.0, value=72.0, step=12.0)
        num_points = st.slider("Number of time points", min_value=10, max_value=500, value=100)

    with st.expander("Hypoxia Impact Factors"):
        fA2 = st.number_input("A2 region mRNA degradation factor", min_value=0.0, value=2.1, step=0.1,
                              help="Factor by which mRNA degradation is increased in A2 region")
        fA3 = st.number_input("A3 region mRNA degradation factor", min_value=0.0, value=5.0, step=0.5,
                              help="Factor by which mRNA degradation is increased in A3 region")
        hypoxia_factor_A2 = st.number_input("A2 region protein expression factor", min_value=0.0, value=0.5, step=0.1,
                                            help="Factor by which protein expression is reduced in A2 region")
        hypoxia_factor_A3 = st.number_input("A3 region protein expression factor", min_value=0.0, value=0.25, step=0.05,
                                            help="Factor by which protein expression is reduced in A3 region")


# Define ODE system
def ode_system(t, y, CL, Vc, k_uptake, k12, k21, k13, k31, k14, k41, k15, k51,
               V_L, V_K, V_A1, V_A2, V_A3, k_protein, k_deg_mRNA,
               k_deg_protein, fA2, fA3, hypoxia_factor_A2, hypoxia_factor_A3, dose):
    # Unpack state variables
    Cc, Cp, CA1, CA2, CA3, mRNA_A1, mRNA_A2, mRNA_A3, Protein_A1, Protein_A2, Protein_A3 = y

    # Pharmacokinetic differential equations
    dCc_dt = (-k12 * Cc + k21 * Cp - k13 * Cc + k31 * CA1
              - k14 * Cc + k41 * CA2 - k15 * Cc + k51 * CA3 - CL * Cc / Vc)
    dCp_dt = k12 * Cc - k21 * Cp
    dCA1_dt = k13 * Cc - k31 * CA1
    dCA2_dt = k14 * Cc - k41 * CA2
    dCA3_dt = k15 * Cc - k51 * CA3

    # Pharmacodynamic differential equations (with hypoxia effects)
    dmRNA_A1_dt = k_uptake * CA1 - k_deg_mRNA * mRNA_A1
    dmRNA_A2_dt = k_uptake * CA2 - k_deg_mRNA * mRNA_A2 * fA2
    dmRNA_A3_dt = k_uptake * CA3 - k_deg_mRNA * mRNA_A3 * fA3

    dProtein_A1_dt = k_protein * mRNA_A1 - k_deg_protein * Protein_A1
    dProtein_A2_dt = k_protein * mRNA_A2 * hypoxia_factor_A2 - k_deg_protein * Protein_A2
    dProtein_A3_dt = k_protein * mRNA_A3 * hypoxia_factor_A3 - k_deg_protein * Protein_A3

    return [dCc_dt, dCp_dt, dCA1_dt, dCA2_dt, dCA3_dt,
            dmRNA_A1_dt, dmRNA_A2_dt, dmRNA_A3_dt,
            dProtein_A1_dt, dProtein_A2_dt, dProtein_A3_dt]


# Run simulation button
if st.button("Run Simulation", type="primary"):
    with st.spinner("Calculating..."):
        # Time points
        t = np.linspace(0, t_end, num_points)

        # Initial conditions
        y0 = np.zeros(11)
        y0[0] = dose  # Initial drug amount in central compartment

        # Parameter tuple
        params = (CL, Vc, k_uptake, k12, k21, k13, k31, k14, k41, k15, k51,
                  V_L, V_K, V_A1, V_A2, V_A3, k_protein, k_deg_mRNA,
                  k_deg_protein, fA2, fA3, hypoxia_factor_A2, hypoxia_factor_A3, dose)

        # Solve differential equations
        solution = solve_ivp(ode_system, [0, t_end], y0, args=params,
                             method='LSODA', t_eval=t)

        T = solution.t
        Y = solution.y.T

        # Extract results
        Cc = Y[:, 0] / Vc  # Central compartment drug concentration
        Cp = Y[:, 1] / V_L  # Peripheral compartment drug concentration
        CA1 = Y[:, 2] / V_A1  # Liver A1 drug concentration
        CA2 = Y[:, 3] / V_A2  # Liver A2 drug concentration
        CA3 = Y[:, 4] / V_A3  # Liver A3 drug concentration
        mRNA_A1 = Y[:, 5]  # Liver A1 mRNA level
        mRNA_A2 = Y[:, 6]  # Liver A2 mRNA level
        mRNA_A3 = Y[:, 7]  # Liver A3 mRNA level
        Protein_A1 = Y[:, 8]  # Liver A1 protein level
        Protein_A2 = Y[:, 9]  # Liver A2 protein level
        Protein_A3 = Y[:, 10]  # Liver A3 protein level

        # Display results in tabs
        tab1, tab2, tab3 = st.tabs(["Drug Concentration", "mRNA Levels", "Protein Levels"])

        with tab1:
            fig1, ax1 = plt.subplots(figsize=(10, 6))
            ax1.plot(T, Cc, 'b-', label='Central Compartment')
            ax1.plot(T, CA1, 'g-', label='Liver A1 (Oxygen-rich)')
            ax1.plot(T, CA2, 'm-', label='Liver A2 (Moderate hypoxia)')
            ax1.plot(T, CA3, 'c-', label='Liver A3 (Severe hypoxia)')
            ax1.set_title('Drug Concentration vs Time')
            ax1.set_xlabel('Time (h)')
            ax1.set_ylabel('Drug Concentration (mg/L)')
            ax1.legend()
            ax1.grid(True)
            st.pyplot(fig1)

        with tab2:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            ax2.plot(T, mRNA_A1, 'g-', label='Liver A1 mRNA')
            ax2.plot(T, mRNA_A2, 'm-', label='Liver A2 mRNA')
            ax2.plot(T, mRNA_A3, 'c-', label='Liver A3 mRNA')
            ax2.set_title('mRNA Level vs Time')
            ax2.set_xlabel('Time (h)')
            ax2.set_ylabel('mRNA Level (mg)')
            ax2.legend()
            ax2.grid(True)
            st.pyplot(fig2)

        with tab3:
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            ax3.plot(T, Protein_A1, 'g-', label='Liver A1 Protein')
            ax3.plot(T, Protein_A2, 'm-', label='Liver A2 Protein')
            ax3.plot(T, Protein_A3, 'c-', label='Liver A3 Protein')
            ax3.set_title('Protein Level vs Time')
            ax3.set_xlabel('Time (h)')
            ax3.set_ylabel('Protein Level (mg)')
            ax3.legend()
            ax3.grid(True)
            st.pyplot(fig3)

        # Display final numerical results
        st.subheader("Simulation Results at End Time")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Central compartment concentration", f"{Cc[-1]:.4f} mg/L")
            st.metric("Peripheral compartment concentration", f"{Cp[-1]:.4f} mg/L")
            st.metric("Liver A1 concentration", f"{CA1[-1]:.4f} mg/L")

        with col2:
            st.metric("Liver A2 concentration", f"{CA2[-1]:.4f} mg/L")
            st.metric("Liver A3 concentration", f"{CA3[-1]:.4f} mg/L")
            st.metric("Liver A1 mRNA level", f"{mRNA_A1[-1]:.4f} mg")

        with col3:
            st.metric("Liver A2 mRNA level", f"{mRNA_A2[-1]:.4f} mg")
            st.metric("Liver A3 mRNA level", f"{mRNA_A3[-1]:.4f} mg")
            st.metric("Liver A1 Protein level", f"{Protein_A1[-1]:.4f} mg")

        # Add download button for data
        csv_data = np.column_stack(
            (T, Cc, Cp, CA1, CA2, CA3, mRNA_A1, mRNA_A2, mRNA_A3, Protein_A1, Protein_A2, Protein_A3))
        csv_header = "Time(h),Central_compartment(mg/L),Peripheral_compartment(mg/L),Liver_A1(mg/L),Liver_A2(mg/L),Liver_A3(mg/L),Liver_A1_mRNA(mg),Liver_A2_mRNA(mg),Liver_A3_mRNA(mg),Liver_A1_Protein(mg),Liver_A2_Protein(mg),Liver_A3_Protein(mg)"
        np.savetxt("pkpd_results.csv", csv_data, delimiter=",", header=csv_header, comments="")

        with open("pkpd_results.csv", "rb") as file:
            st.download_button(
                label="Download Simulation Data (CSV)",
                data=file,
                file_name="pkpd_simulation_results.csv",
                mime="text/csv"
            )

# Add instructions
with st.expander("Instructions"):
    st.markdown("""
    1. Adjust model parameters in the sidebar
    2. Click the "Run Simulation" button to calculate
    3. View results in different tabs
    4. Analyze key metrics at simulation end time
    5. Download complete simulation data for further analysis

    **Parameter Descriptions:**
    - **Pharmacokinetic Parameters**: Control drug absorption, distribution, metabolism, and excretion
    - **Inter-compartmental Transfer Parameters**: Control drug transfer rates between different organs
    - **Volume Parameters**: Volume sizes of different compartments
    - **mRNA and Protein Parameters**: Control mRNA and protein generation and degradation rates
    - **Hypoxia Impact Factors**: Simulate effects of different hypoxia conditions on drug efficacy
    """)

# Footer
st.markdown("---")
st.caption("PKPD Model Simulator © 2023 | For research on mRNA drug distribution in hypoxic liver tumors")