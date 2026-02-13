"""
Módulo: correntes.py
Descrição: Cálculo das densidades de corrente de elétrons (Jn) e buracos (Jp) a partir das soluções n(x), p(x), psi(x).
           J_n = q * mu_n * n * E + q * Dn * dn/dx
           J_p = q * mu_p * p * E - q * Dp * dp/dx
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import CARGA_ELEMENTAR, CONSTANTE_BOLTZMANN
from .mobilidade_total import mobilidade_total

def calcular_correntes(x_nodes, psi, n, p, Nd, Na, temperatura=300):
    """
    Calcula J_n(x), J_p(x) e J_total(x).
    
    Args:
        x_nodes (array): Malha espacial (cm).
        psi (array): Potencial (V).
        n (array): Concentração de elétrons (cm^-3).
        p (array): Concentração de buracos (cm^-3).
        Nd, Na (array): Dopagem.
        temperatura (float): T (K).
        
    Returns:
        tuple: (J_n, J_p, J_total) em A/cm^2. Arrays de tamanho N-1 (definidos nas arestas).
    """
    N = len(x_nodes)
    q = CARGA_ELEMENTAR
    vt = (CONSTANTE_BOLTZMANN * temperatura) / q
    
    J_n = np.zeros(N-1)
    J_p = np.zeros(N-1)
    
    h = np.diff(x_nodes)
    
    # Campo Elétrico E = -dpsi/dx (definido na aresta)
    E_field = -(np.diff(psi) / h)
    
    # Mobilidade
    N_ion = Nd + Na
    
    for i in range(N-1):
        # Valores médios na aresta
        mu_n_avg = 0.5 * (mobilidade_total(temperatura, N_ion[i], 'eletron') + mobilidade_total(temperatura, N_ion[i+1], 'eletron'))
        mu_p_avg = 0.5 * (mobilidade_total(temperatura, N_ion[i], 'buraco') + mobilidade_total(temperatura, N_ion[i+1], 'buraco'))
        
        Dn = mu_n_avg * vt
        Dp = mu_p_avg * vt
        
        n_avg = 0.5 * (n[i] + n[i+1])
        p_avg = 0.5 * (p[i] + p[i+1])
        
        dn_dx = (n[i+1] - n[i]) / h[i]
        dp_dx = (p[i+1] - p[i]) / h[i]
        
        # Drift-Diffusion Discreto
        # J_n = q * mu_n * n * E + q * Dn * dn/dx
        # J_p = q * mu_p * p * E - q * Dp * dp/dx
        
        # Scharfetter-Gummel Flux (melhor consistência com o solver)
        # J_n_SG = q * Dn / h * [ n[i+1]*B(dpsi/vt) - n[i]*B(-dpsi/vt) ]
        # Usar SG para cálculo da corrente saída é muito mais preciso que DD simples com média aritmética.
        
        delta_psi_norm = (psi[i+1] - psi[i]) / vt
        factor_n = (q * Dn) / h[i]
        factor_p = (q * Dp) / h[i]
        
        def bernoulli(x):
            if abs(x) < 1e-4: return 1.0 - x/2.0
            if x > 100: return 0.0
            if x < -100: return -x
            return x / (np.exp(x) - 1.0)
            
        # J_n = factor_n * ( n[i+1]*B(dpsi) - n[i]*B(-dpsi) )
        # Correção: O fluxo n vai contra o gradiente de potencial p (drift elétron oposto ao campo E).
        # Fluxo i->i+1. E aponta i->i+1 se psi[i] > psi[i+1].
        # Se psi decresce, dpsi < 0. E > 0. Elétron drift < 0 (i+1 -> i).
        # B(dpsi) para dpsi < 0 -> B(-neg) -> pos.
        # B(-dpsi) para dpsi < 0 -> B(pos) -> pequeno.
        # Termos: n[i+1]*B(dpsi) - n[i]*B(-dpsi)
        # Se dpsi large neg (campo forte pra direita): B(dpsi) -> -dpsi (pos). B(-dpsi) -> 0.
        # J ~ factor * n[i+1] * (-dpsi) ~ q*mu*n[i+1]*(-dpsi/h) ~ q*mu*n*E.
        # Mas n drift deve ser -q*mu*n*E.
        # Se E > 0, J_drift_n > 0? Não. J = -q n v. v = -mu E. J = -q n (-mu E) = q mu n E.
        # J deve ser positivo se E local empurra p direita.
        # Minha fórmula SG parece dar J positivo se dpsi < 0?
        # dpsi < 0 => psi[i+1] < psi[i] => E > 0.
        # Termo n[i+1]*(-dpsi) > 0.
        # Sim.
        
        J_n[i] = factor_n * (n[i+1] * bernoulli(delta_psi_norm) - n[i] * bernoulli(-delta_psi_norm))
        
        # J_p = - (q * Dp / h) * [ p[i+1]*B(-dpsi) - p[i]*B(dpsi) ]
        # Checando: dpsi < 0 => E > 0. Jp deve ser > 0.
        # B(-dpsi) -> B(pos) -> pequeno. B(dpsi) -> B(neg) -> -dpsi (pos).
        # Termo: -factor * [ small - p[i]*pos ] -> pos.
        # Sim.
        
        J_p[i] = -factor_p * (p[i+1] * bernoulli(-delta_psi_norm) - p[i] * bernoulli(delta_psi_norm))
        
    J_total = J_n + J_p
    
    return J_n, J_p, J_total
