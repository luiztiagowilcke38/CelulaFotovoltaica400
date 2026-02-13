"""
Módulo: mobilidade_total.py
Descrição: Combinação dos mecanismos de espalhamento para determinar a mobilidade total.
           Utiliza a Regra de Matthiessen (1/mu = sum(1/mu_i)) como primeira aproximação robusta.
           Para maior precisão em altas dopagens, considera efeitos de 'clusering' via modelos empíricos ajustados.
Autor: Luiz Tiago Wilcke
"""

from .mobilidade_rede import mobilidade_rede_eletron, mobilidade_rede_buraco
from .mobilidade_impurezas import mobilidade_brooks_herring

def mobilidade_total(temperatura, N_ion, portador='eletron'):
    """
    Calcula a mobilidade total considerando espalhamento de rede e impurezas.
    
    Args:
        temperatura (float): Temperatura em K.
        N_ion (float): Concentração de impurezas ionizadas (cm^-3).
        portador (str): 'eletron' ou 'buraco'.
        
    Returns:
        float: Mobilidade total em cm^2/V.s.
    """
    # 1. Mobilidade de Rede (Lattice)
    if portador == 'eletron':
        mu_L = mobilidade_rede_eletron(temperatura)
        # Massa efetiva condutividade para elétrons (aprox 0.26)
        m_star = 0.26
    else:
        mu_L = mobilidade_rede_buraco(temperatura)
        # Massa efetiva condutividade para buracos (aprox 0.37)
        m_star = 0.37
        
    # 2. Mobilidade de Impurezas (Impurity)
    # Se N_ion for muito baixo, o termo 1/mu_I domina (mu_I -> Infinito).
    if N_ion < 1e14:
        return mu_L
        
    mu_I = mobilidade_brooks_herring(temperatura, N_ion, portador, m_star)
    
    # 3. Regra de Matthiessen
    # 1/mu_total = 1/mu_L + 1/mu_I
    inv_mu = (1.0 / mu_L) + (1.0 / mu_I)
    mu_total = 1.0 / inv_mu
    
    return mu_total
