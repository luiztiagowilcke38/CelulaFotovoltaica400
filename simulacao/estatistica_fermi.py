"""
Módulo: estatistica_fermi.py
Descrição: Cálculo das Integrais de Fermi-Dirac de ordem j.
Utiliza integração numérica de alta precisão (scipy.integrate.quad) para garantir a física "pesada".
F_j(eta) = (1 / Gamma(j+1)) * int_0^inf (x^j / (exp(x - eta) + 1)) dx
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from scipy.optimize import newton

def fermi_dirac_integral(j, eta):
    """
    Calcula a Integral de Fermi-Dirac de ordem j.
    
    Args:
        j (float): Ordem da integral (ex: 1/2, 3/2).
        eta (float): Nível de Fermi reduzido (Ef - Ec)/kT.
        
    Returns:
        float: Valor da integral F_j(eta).
    """
    # Constante de normalização 1/Gamma(j+1)
    # Gamma(1/2 + 1) = 0.5 * sqrt(pi) -> 0.886227
    pre_fator = 1.0 / gamma(j + 1)
    
    def integrando(x):
        # Para evitar overflow em exp(x - eta) quando x é grande e eta é negativo
        # Se x - eta > 700 (limite do float64), o denominador explode e o termo tende a zero.
        arg = x - eta
        if arg > 700:
            return 0.0
        elif arg < -700:
             # exp(arg) -> 0, denominador -> 1, termo -> x^j
             # Mas cuidado com x^j explodindo.
             # Para x > 0, e arg < -700 significa eta > x + 700.
             # Isso implicaria eta muito grande positivo, degeneração extrema.
             # Nesse caso exp(x-eta) é pequeno. 1/(...) ~ 1.
             return x**j
        
        return (x**j) / (np.exp(arg) + 1)

    # Limite superior de integração: infinito. Scipy lida bem com np.inf se a função decai rápido.
    # O integrando decai exponencialmente para x > eta.
    resultado, erro = quad(integrando, 0, np.inf, epsrel=1e-8)
    
    return pre_fator * resultado

def fermi_dirac_meio(eta):
    """Atalho para F_{1/2}(eta), usada para densidade de portadores."""
    return fermi_dirac_integral(0.5, eta)

def fermi_dirac_inverso_meio(f_valor):
    """
    Calcula eta dado o valor de F_{1/2}(eta) usando Newton-Raphson.
    Útil para encontrar o nível de Fermi a partir da concentração n.
    n = Nc * F_{1/2}(eta)  =>  F_{1/2}(eta) = n / Nc
    
    Args:
        f_valor (float): Valor alvo de F_{1/2}.
        
    Returns:
        float: eta correspondente.
    """
    # Chute inicial: Aproximação de Joyce-Dixon (1977)
    # eta ~ ln(f) + f / sqrt(8)
    if f_valor < 1e-10:
        return -50.0 # Valor muito baixo
        
    eta_inicial = np.log(f_valor) + f_valor * (2.0**-1.5)
    
    def func(e):
        return fermi_dirac_meio(e) - f_valor
        
    def deriv(e):
        # d/d(eta) F_j(eta) = F_{j-1}(eta)
        # Então d/d(eta) F_{1/2} = F_{-1/2}
        return fermi_dirac_integral(-0.5, e)
        
    try:
        # Tenta resolver com Newton. Derivada analítica disponível.
        eta_solucao = newton(func, eta_inicial, fprime=deriv, tol=1e-6, maxiter=50)
        return eta_solucao
    except RuntimeError:
        # Fallback para aproximação se falhar
        return eta_inicial
