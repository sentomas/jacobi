import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PIL import Image
import os
import io

# Jacobi method for symmetric matrices
def jacobi_eigenvalue_algorithm(A, tol=1e-10, max_iterations=100):
    n = A.shape[0]
    V = np.eye(n)
    for _ in range(max_iterations):
        off_diagonal = np.triu(np.abs(A), 1)
        if off_diagonal.max() < tol:
            break
        i, j = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)

        theta = 0.5 * np.arctan2(2 * A[i, j], A[j, j] - A[i, i])
        c, s = np.cos(theta), np.sin(theta)

        J = np.eye(n)
        J[i, i] = c
        J[j, j] = c
        J[i, j] = s
        J[j, i] = -s

        A = J.T @ A @ J
        V = V @ J

    eigenvalues = np.diag(A)
    eigenvectors = V
    return eigenvalues, eigenvectors

# Streamlit UI
st.set_page_config(layout="wide", page_title="Cantilever Beam Vibration", page_icon="📊")
st.markdown("""
    <style>
        body {
            background-color: #f4f4f4;
        }
        .block-container {
            padding-top: 2rem;
        }
        h1, h2, h3, h4 {
            color: #003366;
        }
        .stButton>button {
            background-color: #003366;
            color: white;
        }
        footer {
            visibility: hidden;
        }
    </style>
""", unsafe_allow_html=True)

st.image("https://serinthomas.co.in/assets/logo.png", width=150)
st.title("Cantilever Beam Vibration Analysis using Jacobi Method")
st.markdown("This app computes natural frequencies and mode shapes of a cantilever beam using the Jacobi method.")
st.markdown("For assistance, write to **services@serinthomas.co.in**")

with st.sidebar:
    st.header("Beam Parameters")
    length = st.number_input("Beam Length (m)", min_value=0.1, value=1.0)
    density = st.number_input("Material Density (kg/m³)", min_value=100.0, value=7800.0)
    area = st.number_input("Cross-sectional Area (m²)", min_value=0.0001, value=0.01)
    E = st.number_input("Young's Modulus (Pa)", min_value=1e9, value=2e11)
    n_elements = st.slider("Number of Finite Elements", min_value=2, max_value=10, value=4)
    compute = st.button("Compute Vibration Modes")

if compute:
    n_dof = n_elements
    L_elem = length / n_elements
    m = density * area * L_elem
    k = E * area / L_elem

    M = np.zeros((n_dof, n_dof))
    K = np.zeros((n_dof, n_dof))

    for i in range(n_dof):
        M[i, i] += 2 * m / 6
        if i > 0:
            M[i, i] += m / 6
            M[i, i-1] += m / 6
            M[i-1, i] += m / 6
        if i < n_dof - 1:
            K[i, i] += k
            K[i, i+1] -= k
            K[i+1, i] -= k
            K[i+1, i+1] += k

    try:
        L = np.linalg.cholesky(M)
        Linv = np.linalg.inv(L)
        A = Linv @ K @ Linv.T

        eigenvalues, y_vectors = jacobi_eigenvalue_algorithm(A)
        phi_vectors = np.linalg.solve(L.T, y_vectors)
        frequencies = np.sqrt(np.abs(eigenvalues)) / (2 * np.pi)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Natural Frequencies (Hz)")
            st.write(frequencies)

            st.subheader("Mode Shapes")
            fig, ax = plt.subplots()
            x_vals = np.linspace(0, length, n_dof)
            for i in range(n_dof):
                ax.plot(x_vals, phi_vectors[:, i], label=f"Mode {i+1}")
            ax.set_title("Mode Shapes")
            ax.set_xlabel("Beam Length (m)")
            ax.set_ylabel("Displacement")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

            st.download_button("Download Frequencies", data=''.join(map(str, frequencies)), file_name="frequencies.txt")

        with col2:
            st.subheader("Select Mode for Animation")
            selected_mode = st.selectbox("Choose a mode to animate", [f"Mode {i+1}" for i in range(n_dof)])
            mode_index = int(selected_mode.split()[1]) - 1

            fig2, ax2 = plt.subplots()
            line, = ax2.plot([], [], 'b-', lw=2)
            ax2.set_xlim(0, length)
            amp = np.max(np.abs(phi_vectors[:, mode_index]))
            if amp == 0:
                amp = 1.0
            ax2.set_ylim(-1.2 * amp, 1.2 * amp)
            ax2.set_title(f"Beam Vibration - {selected_mode}")
            ax2.set_xlabel("Beam Length (m)")
            ax2.set_ylabel("Displacement")

            def animate(t):
                y = phi_vectors[:, mode_index] * np.sin(2 * np.pi * frequencies[mode_index] * (t / 50.0))
                line.set_data(x_vals, y)
                return (line,)

            ani = animation.FuncAnimation(fig2, animate, frames=100, interval=50, blit=True)

            gif_path = f"beam_mode{mode_index+1}.gif"
            ani.save(gif_path, writer='pillow')
            st.image(gif_path, caption=f"Beam Vibration Animation - {selected_mode}")
            plt.close(fig2)
            try:
                os.remove(gif_path)
            except OSError:
                pass

    except np.linalg.LinAlgError:
        st.error("Mass matrix M must be symmetric positive definite for Cholesky decomposition.")