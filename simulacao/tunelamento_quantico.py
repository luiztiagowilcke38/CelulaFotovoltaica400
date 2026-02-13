"""
Módulo: tunelamento_quantico.py
Descrição: Cálculo da probabilidade de Tunelamento Banda-a-Banda (Band-to-Band Tunneling - BTBT).
           Utiliza a Aproximação WKB para calcular a probabilidade de transmissão sob altos campos elétricos.
           Implementa o modelo de Kane para geração por tunelamento.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import (
    CONSTANTE_PLANCK_REDUZIDA,
    CARGA_ELEMENTAR,
    MASSA_REPOUSO_ELETRON
)
from .bandas_energia import bandgap_intrinsico
from .massa_efetiva import (
    massa_efetiva_condutividade_eletron, 
    massa_efetiva_condutividade_buraco
)

def probabilidade_transmissao_wkb(E, V_x, x_arr, massa_eff):
    """
    Calcula a probabilidade de transmissão de uma partícula através de uma barreira de potencial V(x) 
    usando a aproximação WKB (Wentzel-Kramers-Brillouin).
    
    Args:
        E (float): Energia da partícula (J).
        V_x (array): Array de valores do potencial V(x) (J).
        x_arr (array): Array de posições x correspondentes (m).
        massa_eff (float): Massa efetiva (kg).
        
    Returns:
        float: Probabilidade de transmissão T ~ exp(-2 * integral(k(x) dx)).
    """
    # Identificar região clássicamente proibida onde E < V(x)
    regiao_proibida = V_x > E
    
    if not np.any(regiao_proibida):
        return 1.0 # Transmissão total se não há barreira
        
    V_proibido = V_x[regiao_proibida]
    x_proibido = x_arr[regiao_proibida]
    
    # Calcular o momento imaginário k(x) na região proibida
    # k(x) = sqrt(2m(V(x) - E)) / hbar
    diff_E = V_proibido - E
    k_x = np.sqrt(2 * massa_eff * diff_E) / CONSTANTE_PLANCK_REDUZIDA
    
    # Integrar k(x) dx numericame
    if len(x_proibido) < 2:
        integral = 0.0
    else:
        # Usar regra do trapézio simples
        integral = np.trapz(k_x, x_proibido)
        
    # Probabilidade de transmissão
    # T = exp(-2 * integral)
    T = np.exp(-2 * integral)
    
    return T

def taxa_geracao_kane(campo_eletrico, temperatura=300):
    """
    Calcula a taxa de geração de portadores por unidade de volume devido ao tunelamento banda-a-banda (modelo de Kane).
    G_BTBT = A * E^2 * exp(-B / E)
    
    Args:
        campo_eletrico (float): Magnitude do campo elétrico (V/cm).
        temperatura (float): Temperatura em K.
        
    Returns:
        float: Taxa de geração (cm^-3 s^-1).
    """
    # Conversões e Constantes
    E_field = abs(campo_eletrico) # V/cm
    if E_field < 1e4:
        return 0.0
        
    # Massa reduzida efetiva m_r = (1/m_e + 1/m_h)^-1
    m_e = massa_efetiva_condutividade_eletron(temperatura) * MASSA_REPOUSO_ELETRON
    m_h = massa_efetiva_condutividade_buraco(temperatura) * MASSA_REPOUSO_ELETRON
    m_r = (m_e * m_h) / (m_e + m_h)
    
    Eg = bandgap_intrinsico(temperatura) # eV
    Eg_joule = Eg * CARGA_ELEMENTAR
    
    # Parâmetros de Kane
    # A = (q^2 * m_r^0.5) / (18 * pi * hbar^2 * Eg^0.5) (Unidades SI, cuidado)
    # Forma simplificada para Si:
    # A_kane ~ 3.5e19 cm^-1 s^-1 V^-2
    # B_kane ~ 2.25e7 V/cm
    
    # Vamos calcular B_kane fisicamente:
    # B = (pi * m_r^0.5 * Eg^1.5) / (2 * q * hbar)
    # Convertendo para V/m
    B_si = (np.pi * np.sqrt(m_r) * np.power(Eg_joule, 1.5)) / (2 * CARGA_ELEMENTAR * CONSTANTE_PLANCK_REDUZIDA)
    B_cm = B_si * 1e-2 # V/cm
    
    # Pre-fator A:
    # A = q^2 / (hbar^2) * ...
    # Usaremos valores típicos ajustados para Si para estabilidade
    A_kane = 3.5e19 # cm^-1 s^-1 V^-2
    B_kane = 2.25e7 # V/cm (Valor típico para Eg ~ 1.12eV)
    
    # Recalculando B com temperatura
    # B varia com Eg^1.5
    B_ajustado = B_kane * (Eg / 1.12)**1.5
    
    generacao = A_kane * (E_field**2) * np.exp(-B_ajustado / E_field)
    
    return generacao
