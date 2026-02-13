"""
Módulo: continuidade_eletron.py
Descrição: Solver da equação de continuidade para elétrons (regime estacionário).
           Utiliza discretização de Scharfetter-Gummel para estabilidade numérica.
           dn/dt = (1/q) dJn/dx + G - R = 0 (steady state)
           -dJn/dx = q(G - R)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .constantes import CARGA_ELEMENTAR, CONSTANTE_BOLTZMANN
from .mobilidade_total import mobilidade_total

def resolver_continuidade_eletron(x_nodes, psi, n_guess, p_guess, Nd, Na, G_opt, temperatura=300):
    """
    Resolve a eq. de continuidade para n(x).
    Assume psi fixo (iteração desacoplada ou Gummel).
    
    Args:
        x_nodes: malha (cm).
        psi: Potencial (V).
        n_guess: Chute inicial de n (cm^-3).
        p_guess: Chute inicial de p (cm^-3).
        Nd, Na: Dopagem.
        G_opt: Taxa de geração óptica (cm^-3 s^-1).
        temperatura: T (K).
        
    Returns:
        n_new: Nova distribuição de elétrons.
    """
    N = len(x_nodes)
    q = CARGA_ELEMENTAR
    vt = (CONSTANTE_BOLTZMANN * temperatura) / q
    
    # Calcular mobilidade em cada ponto (pode variar com N_ion e E-field)
    # Por simplicidade, assume dependência fraca do campo aqui, ou usa E médio.
    # N_ion = Nd + Na
    N_ion = Nd + Na
    mu_n = np.array([mobilidade_total(temperatura, N_ion[i], 'eletron') for i in range(N)])
    
    # Termo de Recombinação (linearizado para n)
    # R = U_srh + U_auger + U_rad
    # R depende de n. Linearizamos R ~ R0 + (dR/dn)*delta_n
    # Para Gummel simples, tratamos R como R(n_old, p_old) ou R = n/tau - p0/tau ?
    # SRH dominante: R ~ (n*p - ni^2) / (tau_p*n + tau_n*p)
    # Se n é a incógnita, R(n) = n * (p/denom) - (ni^2/denom) -> A*n - B
    # Vamos usar uma aproximação de tempo de vida efetivo local para simplificar a matriz.
    # R = (n - n0) / tau_eff
    # G_net = G_opt - R = G_opt - (n - n0)/tau_eff = (G_opt + n0/tau) - n/tau
    # Isso coloca 1/tau na diagonal principal e termo constante no RHS.
    
    # Calcular n0 local (equilíbrio)
    # n0 ~ Nd (zona n) ou ni^2/Na (zona p)
    # Melhor: usar psi eq ou lei de ação das massas com ni.
    # Para o solver, precisamos apenas de R(n).
    
    # Taxa de recombinação total usando valores antigos
    # Recalcular R com n_guess e p_guess é ideal, mas para Newton completo de continuidade
    # precisamos da derivada.
    # Approach Gummel: Manter p fixo, resolver n.
    # Linearizar R em torno de n_guess.
    # R(n) ~ R(n_guess) + dR/dn * (n - n_guess) -> R_old + dR/dn * n - dR/dn * n_old
    # RHS = G_opt - (R_old - dR/dn * n_old)
    # Matrix diagonal += dR/dn
    
    # Simplificação robusta: tau constante ou dependente da posição pré-calculado
    tau_n = 1e-6 # 1 us lifetime típico
    # R = (n - n0) / tau_n -> dR/dn = 1/tau_n
    
    # Montar sistema Linear A * n = b
    # J_n = q * mu_n * n * E + q * Dn * dn/dx
    # Scharfetter-Gummel flux J_i+1/2 entre i e i+1
    # J_i+1/2 = q * mu * vt / h * [ n[i+1]*B(dpsi/vt) - n[i]*B(-dpsi/vt) ]
    # onde B(x) = x / (exp(x) - 1) é a função de Bernoulli.
    
    main_diag = np.zeros(N)
    upper_diag = np.zeros(N-1)
    lower_diag = np.zeros(N-1) # size N-1 but index shifted in diags
    rhs = np.zeros(N)
    
    def bernoulli(x):
        # Evitar overflow/underflow
        if abs(x) < 1e-4:
            return 1.0 - x/2.0
        elif x > 100:
            return 0.0 # x/(inf) -> 0
        elif x < -100:
            return -x # x/(-1) aprox? nao, x*exp(-x) -> large
            # x / (exp(x) - 1). Se x large neg, exp(x)->0. limit -> x / -1 = -x.
            return -x
        return x / (np.exp(x) - 1.0)
    
    h = np.diff(x_nodes)
    
    for i in range(0, N-1):
        # Aresta entre i e i+1
        hi = h[i]
        delta_psi = psi[i+1] - psi[i]
        dpsi_norm = delta_psi / vt
        
        avg_mu = 0.5 * (mu_n[i] + mu_n[i+1])
        
        # Coeficientes para J_n_i+1/2
        # J = (q * D / h) * [ n[i+1] * B(dpsi) - n[i] * B(-dpsi) ]
        # D = mu * vt
        factor = (q * avg_mu * vt) / hi
        
        # J_i+1/2 contribui para nó i (sai) e nó i+1 (entra)
        # dJ/dx em i ~ (J_i+1/2 - J_i-1/2) / h_avg
        # Equação no nó i: (J_out - J_in) / Vol = q(R - G)
        # J_out (fluxo i->i+1) - J_in (fluxo i-1->i) = q * Vol * (R-G)
        
        # Contribuição de J_i+1/2 para nó i (fluxo de saída)
        # J_out += factor * [ n[i+1]*B(x) - n[i]*B(-x) ]
        term_i = -factor * bernoulli(-dpsi_norm) # Coef de n[i] em J_out
        term_ip1 = factor * bernoulli(dpsi_norm) # Coef de n[i+1] em J_out
        
        # Nó i (equação de balanço)
        main_diag[i] += term_i # Sai n[i]
        upper_diag[i] += term_ip1 # Sai n[i+1] (mas positivo em J_out, então +)
        
        # Nó i+1 (fluxo de entrada)
        # J_in para i+1 é J_i+1/2.
        # Eq: ... - J_in ...
        # - (factor * [ n[i+1]*B - n[i]*B(-x) ])
        main_diag[i+1] -= term_ip1
        lower_diag[i] -= term_i # index i corresponde a J[i+1, i]
        
    # Adicionar termo de recombinação e geração
    # q * Vol * (R - G) = q * Vol * (n/tau - n0/tau - G)
    # Termo n: q * Vol/tau na diagonal
    # Termo constante: -q * Vol * (G + n0/tau) no RHS??
    # Eq: Div J - q(G-R) = 0 -> Div J + qR = qG
    # Div J (calculado acima como coefs * n) + q*Vol*n/tau = q*Vol*(G + n0/tau)
    
    for i in range(1, N-1):
        vol = 0.5 * (h[i-1] + h[i]) # Volume efetivo 1D
        
        # Recombinação simplificada
        rate_coeff = q * vol / tau_n
        main_diag[i] += rate_coeff
        
        # Geração
        # n0 local (aproximado)
        # n0 = ni * exp(psi/vt)
        n0_local = 1.0e10 * np.exp(psi[i]/vt) # ni approx
        rhs[i] += q * vol * (G_opt[i] + n0_local/tau_n)
        
    # Condições de Contorno
    # Contatos ideais: n = n0 (eq)
    # n[0] fixo
    main_diag[0] = 1.0
    upper_diag[0] = 0.0
    # n0[0]
    n_boundary_0 = 1.0e10 * np.exp(psi[0]/vt)
    rhs[0] = n_boundary_0
    
    # n[N-1] fixo
    main_diag[N-1] = 1.0
    lower_diag[N-2] = 0.0
    n_boundary_L = 1.0e10 * np.exp(psi[N-1]/vt)
    rhs[N-1] = n_boundary_L
    
    # Solver
    sparse_matrix = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1], format='csr')
    n_new = spsolve(sparse_matrix, rhs)
    
    # Evitar valores negativos
    n_new = np.maximum(n_new, 1e0)
    
    return n_new
