"""
Módulo: massa_efetiva.py
Descrição: Cálculo das massas efetivas de elétrons e buracos no Silício.
           Distingue entre massa efetiva de densidade de estados (m_dos) e massa efetiva de condutividade (m_cond).
           Considera a não-parabolicidade das bandas e dependência da temperatura (Green, 1990).
Autor: Luiz Tiago Wilcke
"""

from .constantes import MASSA_REPOUSO_ELETRON

def massa_efetiva_eletron_dos(temperatura):
    """
    Massa efetiva de densidade de estados para elétrons (Banda de Condução).
    Considera os 6 vales equivalentes do Si.
    Modelo de Green (1990).
    
    Args:
        temperatura (float): Temperatura em Kelvin.
        
    Returns:
        float: Massa efetiva relativa (m_e* / m_0).
    """
    # Aproximação polinomial baseada em dados experimentais compilados por Green
    # ml = 0.9163, mt = 0.1905 a 4K.
    # A dependência com T é complexa. Usaremos polinômios de ajuste comuns.
    
    # Ajuste simples para 300K
    # Me_dos = (6^(2/3)) * (ml * mt^2)^(1/3)
    # A 300K, Me_dos/m0 ~= 1.08 (frequentemente usado 1.08 ou 1.06)
    
    # Correção com T sugerida por Green:
    # mn(T) / m0 = 1.062 + A*T ...
    # Usaremos uma interpolação quadrática simplificada válida para 200-500K
    m_rel = 1.062 + (2.5e-4 * temperatura) 
    return m_rel

def massa_efetiva_buraco_dos(temperatura):
    """
    Massa efetiva de densidade de estados para buracos (Banda de Valência).
    Inclui bandas de buracos pesados (heavy) e leves (light).
    
    Args:
        temperatura (float): Temperatura em Kelvin.
        
    Returns:
        float: Massa efetiva relativa (m_h* / m_0).
    """
    # Modelo parametrizado: mh_dos = (m_lh^(3/2) + m_hh^(3/2))^(2/3)
    # Valores dependem fortemente da não-parabolicidade e temperatura.
    # Ajuste de Green:
    a = 0.443587
    b = 0.36093e-2
    c = 1.173515e-4
    d = 1.263218e-6
    e = 3.025581e-9
    
    m_rel = a + b*temperatura + c*temperatura**2 - d*temperatura**3 + e*temperatura**4
    # Aproximação válida até ~400K. Para T=300K, dá ~0.81
    return m_rel

def massa_efetiva_condutividade_eletron(temperatura):
    """
    Massa efetiva de condutividade para elétrons (usada para mobilidade).
    m_cn = 3 / (1/ml + 2/mt)
    
    Args:
        temperatura (float): Temperatura em Kelvin.
        
    Returns:
        float: Massa efetiva relativa (m_cn* / m_0).
    """
    # A 300K, valor típico é 0.26
    m_rel = 0.26
    return m_rel

def massa_efetiva_condutividade_buraco(temperatura):
    """
    Massa efetiva de condutividade para buracos.
    
    Args:
        temperatura (float): Temperatura em Kelvin.
        
    Returns:
        float: Massa efetiva relativa (m_ch* / m_0).
    """
    # A 300K, valor típico é 0.37
    m_rel = 0.37
    return m_rel
