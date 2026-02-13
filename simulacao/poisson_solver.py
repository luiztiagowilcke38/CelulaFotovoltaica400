"""
Módulo: poisson_solver.py
Descrição: Solver numérico para a Equação de Poisson 1D não-linear.
           Utiliza método de Newton-Raphson para resolver o potencial eletrostático psi(x).
           d/dx (epsilon * d_psi/dx) = -q * (p - n + Nd - Na)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .constantes import CARGA_ELEMENTAR, CONSTANTE_BOLTZMANN, JOULE_PARA_EV, PERMISSIVIDADE_VACUO
from .silicio_props import PERMISSIVIDADE_SI
from .concentracao_intrinseca import concentracao_intrinseca_ni

def resolver_poisson_equilibrio(x_nodes, Nd, Na, temperatura=300, max_iter=50, tol=1e-6):
    """
    Resolve a equação de Poisson em equilíbrio termodinâmico para obter o potencial psi(x).
    
    Args:
        x_nodes (array): Malha espacial (cm).
        Nd (array): Concentração de doadores (cm^-3).
        Na (array): Concentração de aceitadores (cm^-3).
        temperatura (float): Temperatura em K.
        
    Returns:
        array: Potencial eletrostático psi (V).
    """
    N = len(x_nodes)
    q = CARGA_ELEMENTAR
    epsilon = PERMISSIVIDADE_SI * 1e-2 # F/cm (para consistência com Nd em cm^-3 e x em cm)
    # Epsilon = 11.68 * 8.85e-14 F/cm ~ 1e-12 F/cm
    # q ~ 1.6e-19 C
    # q/eps ~ 1.6e-7 V.cm
    vt = (CONSTANTE_BOLTZMANN * temperatura) / q # Tensão térmica (V)
    ni = concentracao_intrinseca_ni(temperatura) # cm^-3
    
    # Chute inicial: Aproximação de neutralidade de carga local
    # n - p = Nd - Na -> ni*exp(psi/vt) - ni*exp(-psi/vt) = C
    # 2*ni*sinh(psi/vt) = C -> sinh(psi/vt) = C/2ni
    # psi = vt * asinh( (Nd - Na) / 2ni )
    dopagem_liquida = Nd - Na
    psi = vt * np.arcsinh(dopagem_liquida / (2 * ni))
    
    # Newton-Raphson Loop
    # F(psi) = L(psi) - RHS(psi) = 0
    # L(psi) é o operador Laplaciano discreto
    # RHS(psi) = -q/eps * (p - n + C)
    
    for i in range(max_iter):
        # Construir Laplaciano e Jacobiano
        # Malha não-uniforme
        h = np.diff(x_nodes) # h[i] = x[i+1] - x[i]
        
        # Diagonais da matriz Laplaciana D2
        # Para malha não uniforme (x_i-1, x_i, x_i+1)
        # d2psi/dx2 ~ 2 * [ (psi_i+1 - psi_i)/h[i] - (psi_i - psi_i-1)/h[i-1] ] / (h[i] + h[i-1])
        
        main_diag = np.zeros(N)
        upper_diag = np.zeros(N-1)
        lower_diag = np.zeros(N-1)
        
        F = np.zeros(N)
        Jacobian_diag = np.zeros(N)
        
        # Termos de carga (dependentes de psi)
        n = ni * np.exp(psi / vt)
        p = ni * np.exp(-psi / vt)
        rho = q * (p - n + dopagem_liquida) # C/cm^3
        
        # Derivada da carga em relação a psi (para o Jacobiano)
        # d_rho / d_psi = q * (dp/dpsi - dn/dpsi)
        # dp/dpsi = p * (-1/vt)
        # dn/dpsi = n * (1/vt)
        # d_rho / d_psi = -q/vt * (p + n)
        d_rho_d_psi = -(q / vt) * (p + n)
        
        # Preencher sistema linear interior (1 a N-2)
        for k in range(1, N-1):
            h_im1 = h[k-1]
            h_i = h[k]
            avg_h = 0.5 * (h_im1 + h_i) # Denominador do volume de controle
            
            # Coeficientes para discretização conservativa
            coeff_plus = epsilon / h_i
            coeff_minus = epsilon / h_im1
            coeff_center = -(coeff_plus + coeff_minus)
            
            # Resíduo F[k]: D2(psi) + rho = 0 ?
            # D2 ~ (coeff_plus * psi[k+1] + coeff_center * psi[k] + coeff_minus * psi[k-1]) / avg_h ?
            # Forma correta volume finito: flux_out - flux_in = charge
            # eps * (psi[k+1]-psi[k])/h[k] - eps * (psi[k]-psi[k-1])/h[k-1] = -rho[k] * avg_h
            # -> eps/h[k]*psi[k+1] - (eps/h[k]+eps/h[k-1])*psi[k] + eps/h[k-1]*psi[k-1] + rho[k]*avg_h = 0
            
            term_laplacian = coeff_plus * psi[k+1] + coeff_center * psi[k] + coeff_minus * psi[k-1]
            source_term = rho[k] * avg_h # Carga total no volume
            
            F[k] = term_laplacian + source_term
            
            # Jacobiano J[k, j] = dF[k]/dpsi[j]
            # Diagonal principal J[k,k]
            # d(term_laplacian)/dpsi[k] = coeff_center
            # d(source_term)/dpsi[k] = d_rho_d_psi[k] * avg_h
            
            main_diag[k] = coeff_center + d_rho_d_psi[k] * avg_h
            upper_diag[k] = coeff_plus  # J[k, k+1]
            lower_diag[k-1] = coeff_minus # J[k, k-1] (indexação no scipy diags é deslocada)
            
        # Condições de Contorno (Ohmic contacts - Dirichlet)
        # psi[0] e psi[N-1] fixos (Mantenha valores iniciais de equilíbrio)
        # Delta psi = 0 nas bordas -> F[0] = 0, J[0,0] = 1, outros 0
        
        main_diag[0] = 1.0
        main_diag[N-1] = 1.0
        F[0] = 0.0 # psi[0] não muda (Correction = 0)
        F[N-1] = 0.0
        # Upper e Lower border elements must be 0 (default initialized)
        upper_diag[0] = 0.0
        lower_diag[N-2] = 0.0
        
        # Resolver J * delta = -F
        sparse_matrix = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1], format='csr')
        delta_psi = spsolve(sparse_matrix, -F)
        
        # Atualizar psi
        # Amortecimento (damping) para estabilidade
        damping = 1.0
        psi += damping * delta_psi
        
        norm_delta = np.linalg.norm(delta_psi, np.inf)
        if norm_delta < tol:
            print(f"Poisson convergido em {i+1} iterações.")
            return psi
            
    print("Aviso: Poisson não convergiu totalmente.")
    return psi
