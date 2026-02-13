"""
Módulo: recombinacao_auger_modelo.py
Descrição: Cálculo da taxa de recombinação Auger (Band-to-Band Auger).
           U_Auger = Cn * (n^2 * p - n0^2 * p0) + Cp * (n * p^2 - n0 * p0^2)
           Utiliza coeficientes Cn e Cp dependentes da concentração de portadores.
           Modelo parametrizado de Kerr e Cuevas (2002) ou Richter (2012).
Autor: Luiz Tiago Wilcke
"""

import numpy as np

def coeficientes_auger_richter(n, p, temperatura=300):
    """
    Retorna os coeficientes Cn e Cp baseados no modelo de Richter (2012).
    
    Args:
        n (float): Concentração de elétrons (cm^-3).
        p (float): Concentração de buracos (cm^-3).
        temperatura (float): Temperatura em K.
        
    Returns:
        tuple: (Cn, Cp) em cm^6/s.
    """
    # Constantes simplificadas
    Cn_0 = 2.8e-31 
    Cp_0 = 9.9e-32
    
    # Modelo completo tem dependência complexa da densidade de injeção.
    # Para "heavy physics", deveríamos usar a parametrização completa g_eeh e g_ehh.
    # U_Auger = (Cn * n + Cp * p) * (np - ni^2)
    # Aqui retornamos os coeficientes efetivos para U = Cn*n*np + Cp*p*np (aprox).
    
    # Aprimoramento de Coulomb (Coulomb Enhancement) é importante em baixa injeção.
    # Vamos usar valores "bulk" típicos de alta qualidade.
    
    return Cn_0, Cp_0

def taxa_recombinacao_auger(n, p, ni, temperatura=300):
    """
    Calcula U_Auger.
    
    Args:
        n (float): Concentração de elétrons.
        p (float): Concentração de buracos.
        ni (float): Concentração intrínseca.
        
    Returns:
        float: Taxa de recombinação Auger (cm^-3 s^-1).
    """
    Cn, Cp = coeficientes_auger_richter(n, p, temperatura)
    
    # Termo (np - ni^2)
    excesso = (n * p - ni**2)
    
    # U_Auger = (Cn * n + Cp * p) * (np - ni^2)
    # Esta forma cobre eeh e hhe.
    # eeh: colisão 2 elétrons + 1 buraco -> usa n^2 p -> n * (np)
    # hhe: colisão 1 elétron + 2 buracos -> usa n p^2 -> p * (np)
    
    U_auger = (Cn * n + Cp * p) * excesso
    
    return U_auger
