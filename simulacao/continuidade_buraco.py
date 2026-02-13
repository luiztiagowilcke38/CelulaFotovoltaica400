"""
Módulo: continuidade_buraco.py
Descrição: Solver da equação de continuidade para buracos (regime estacionário).
           Utiliza discretização de Scharfetter-Gummel.
           dp/dt = -(1/q) dJp/dx + G - R = 0
           dJp/dx = q(G - R)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .constantes import CARGA_ELEMENTAR, CONSTANTE_BOLTZMANN
from .mobilidade_total import mobilidade_total

def resolver_continuidade_buraco(x_nodes, psi, n_guess, p_guess, Nd, Na, G_opt, temperatura=300):
    """
    Resolve a eq. de continuidade para p(x).
    
    Args:
        x_nodes: malha (cm).
        psi: Potencial (V).
        n_guess: Chute inicial de n.
        p_guess: Chute inicial de p.
        Nd, Na: Dopagem.
        G_opt: Taxa de geração óptica.
        temperatura: T (K).
        
    Returns:
        p_new: Nova distribuição de buracos.
    """
    N = len(x_nodes)
    q = CARGA_ELEMENTAR
    vt = (CONSTANTE_BOLTZMANN * temperatura) / q
    
    N_ion = Nd + Na
    mu_p = np.array([mobilidade_total(temperatura, N_ion[i], 'buraco') for i in range(N)])
    
    tau_p = 1e-6 # Lifetime efetivo base
    
    # Bernoulli function
    def bernoulli(x):
        if abs(x) < 1e-4:
            return 1.0 - x/2.0
        elif x > 100:
            return 0.0
        elif x < -100:
            return -x
        return x / (np.exp(x) - 1.0)
    
    h = np.diff(x_nodes)
    
    main_diag = np.zeros(N)
    upper_diag = np.zeros(N-1)
    lower_diag = np.zeros(N-1)
    rhs = np.zeros(N)
    
    # Montagem da matriz fluxos
    # J_p = q * mu_p * p * E - q * Dp * dp/dx
    # J_p_i+1/2 = -(q * Dp / h) * [ p[i+1]*B(-dpsi) - p[i]*B(dpsi) ]  <-- Atenção ao sinal e B arguments
    # Drift p vai a favor do campo E (-grad psi).
    # J_drift = q*mu*p*E = -q*mu*p*dpsi/dx.
    # Discretização SG para buracos:
    # J_i+1/2 = - (q * mu * vt / h) * [ p[i+1]*B(-dpsi/vt) - p[i]*B(dpsi/vt) ]
    
    for i in range(0, N-1):
        hi = h[i]
        delta_psi = psi[i+1] - psi[i]
        dpsi_norm = delta_psi / vt
        
        avg_mu = 0.5 * (mu_p[i] + mu_p[i+1])
        factor = (q * avg_mu * vt) / hi
        
        # Termos de J_p_i+1/2
        # Coeff de p[i+1]: -factor * B(-dpsi)
        # Coeff de p[i]:   +factor * B(dpsi)
        
        term_ip1 = -factor * bernoulli(-dpsi_norm)
        term_i = factor * bernoulli(dpsi_norm)
        
        # Balanço no nó i: (J_out - J_in) = q(R - G) ?
        # Eq buracos: dJp/dx = q(G - R) -> Div Jp + qR = qG
        # J_out (i->i+1) contribui para div em i como saída (+)
        # J_in (i-1->i) contribui como entrada (-)
        
        # J_out = term_ip1 * p[i+1] + term_i * p[i]
        
        # Nó i
        main_diag[i] += term_i
        upper_diag[i] += term_ip1
        
        # Nó i+1 (entrada J_in = J_i+1/2)
        # - J_in
        main_diag[i+1] -= term_ip1
        lower_diag[i] -= term_i
        
    # Termos de Fonte (G e R)
    # R ~ (p - p0)/tau
    # Div J + q(p - p0)/tau = qG
    # Div J + q*p/tau = q(G + p0/tau)
    
    for i in range(1, N-1):
        vol = 0.5 * (h[i-1] + h[i]) # Volume de controle
        
        # Recombinação
        rate_coeff = q * vol / tau_p
        main_diag[i] += rate_coeff
        
        # Geração + p0
        p0_local = 1.0e10 * np.exp(-psi[i]/vt)
        rhs[i] += q * vol * (G_opt[i] + p0_local/tau_p)

    # Condições de Contorno
    # Contatos ideais
    main_diag[0] = 1.0
    upper_diag[0] = 0.0
    rhs[0] = 1.0e10 * np.exp(-psi[0]/vt)
    
    main_diag[N-1] = 1.0
    lower_diag[N-2] = 0.0
    rhs[N-1] = 1.0e10 * np.exp(-psi[N-1]/vt)
    
    # Solver
    sparse_matrix = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1], format='csr')
    p_new = spsolve(sparse_matrix, rhs)
    
    p_new = np.maximum(p_new, 1e0)
    
    return p_new
