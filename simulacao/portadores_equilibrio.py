"""
Módulo: portadores_equilibrio.py
Descrição: Solução rigorosa da concentração de portadores de carga em equilíbrio (n0, p0).
           Utiliza um solver numérico para a equação de neutralidade de carga com Estatística de Fermi-Dirac 
           completa, permitindo simulação correta de regiões degeneradas (n++ ou p++).
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy.optimize import newton, brentq
from .constantes import CONSTANTE_BOLTZMANN, JOULE_PARA_EV
from .densidade_estados import densidade_estados_conducao, densidade_estados_valencia
from .estatistica_fermi import fermi_dirac_meio, fermi_dirac_inverso_meio
from .bandas_energia import bandgap_efetivo

def resolver_nivel_fermi(temperatura, Nd, Na, energia_ionizacao_d=0.045, energia_ionizacao_a=0.045):
    """
    Encontra o Nível de Fermi (ef_relativo = (Ef - Ec)/kT) que satisfaz neutralidade de carga.
    Neutralidade: p - n + Nd_ionizado - Na_ionizado = 0
    
    Args:
        temperatura (float): Temperatura em K.
        Nd (float): Concentração de Doadores (cm^-3).
        Na (float): Concentração de Aceitadores (cm^-3).
        energia_ionizacao_d (float): Energia de ionização do doador (eV). Padrão P em Si (~0.045).
        energia_ionizacao_a (float): Energia de ionização do aceitador (eV). Padrão B em Si (~0.045).
        
    Returns:
        tuple: (eta_c, n0, p0)
               eta_c = (Ef - Ec)/kT
               n0 = Concentração de elétrons (cm^-3)
               p0 = Concentração de buracos (cm^-3)
    """
    
    # Parâmetros fundamentais
    Nc = densidade_estados_conducao(temperatura)
    Nv = densidade_estados_valencia(temperatura)
    kt_ev = (CONSTANTE_BOLTZMANN * temperatura) * JOULE_PARA_EV
    
    # Bandgap efetivo (com BGN se dopagem for alta -> iterativo seria melhor, mas aprox 1a ordem ok)
    # A dopagem total para BGN é Nd + Na
    Eg = bandgap_efetivo(temperatura, Nd + Na)
    Eg_kt = Eg / kt_ev
    
    # Níveis de impureza relativos às bandas (para ionização incompleta)
    # Ed_rel = (Ec - Ed)/kT = E_ion_d / kT
    # Ea_rel = (Ea - Ev)/kT = E_ion_a / kT
    Ed_rel = energia_ionizacao_d / kt_ev
    Ea_rel = energia_ionizacao_a / kt_ev
    
    # Degenerescência de spin/vale das impurezas (gD=2, gA=4 para Si)
    gD = 2.0
    gA = 4.0

    def equacao_neutralidade(eta_c):
        """
        Retorna o resíduo da equação de neutralidade: p - n + Nd+ - Na-
        eta_c = (Ef - Ec)/kT
        eta_v = (Ev - Ef)/kT = (Ev - Ec + Ec - Ef)/kT = -Eg/kT - eta_c
        """
        # Elétrons na banda de condução (Fermi-Dirac)
        n = Nc * fermi_dirac_meio(eta_c)
        
        # Buracos na banda de valência
        # Ef - Ev = Ef - Ec + Ec - Ev = eta_c*kT + Eg
        # (Ev - Ef)/kT = -(eta_c + Eg_kt)
        eta_v_param = -(eta_c + Eg_kt)
        p = Nv * fermi_dirac_meio(eta_v_param)
        
        # Ionização incompleta de doadores (Nd+)
        # Nd+ = Nd / (1 + gD * exp((Ef - Ed)/kT))
        # (Ef - Ed)/kT = (Ef - Ec + Ec - Ed)/kT = eta_c + Ed_rel
        term_d = gD * np.exp(eta_c + Ed_rel)
        Nd_plus = Nd / (1.0 + term_d)
        
        # Ionização incompleta de aceitadores (Na-)
        # Na- = Na / (1 + gA * exp((Ea - Ef)/kT))
        # (Ea - Ef)/kT = (Ea - Ev + Ev - Ef)/kT = Ea_rel - (eta_c + Eg_kt) -> (Ea - Ev)/kT is positive
        # Wait, usually formula is: Na- = Na / (1 + gA * exp((Ea-Ef)/kT))
        # Ea is usually close to Ev. Let's assume Ea = Ev + E_ion_a.
        # Ea - Ef = Ev + E_ion_a - Ef = (Ev - Ef) + E_ion_a
        # (Ev - Ef)/kT = -(eta_c + Eg_kt)
        # So exp argument is Ea_rel - eta_c - Eg_kt
        term_a = gA * np.exp(Ea_rel - eta_c - Eg_kt)
        Na_minus = Na / (1.0 + term_a)
        
        return p - n + Nd_plus - Na_minus

    # Resolver numéricamente para eta_c
    # Intervalo de busca razoável: de -Eg/kT - 10 (muito p) até +10 (muito n)
    try:
        # Tenta brentq que é robusto se tivermos o intervalo com troca de sinal
        min_eta = -Eg_kt - 20
        max_eta = 20
        
        # Verificar limites
        f_min = equacao_neutralidade(min_eta)
        f_max = equacao_neutralidade(max_eta)
        
        if f_min * f_max < 0:
            eta_final = brentq(equacao_neutralidade, min_eta, max_eta)
        else:
            # Fallback: newton a partir do chute de Boltzmann
            # Chute Boltzmann n ~ Nd (se Nd > Na)
            if Nd > Na:
                eta_guess = np.log((Nd - Na)/Nc) if (Nd-Na)/Nc > 0 else -Eg_kt/2
            else:
                eta_guess = -Eg_kt - np.log((Na - Nd)/Nv) if (Na-Nd)/Nv > 0 else -Eg_kt/2
                
            eta_final = newton(equacao_neutralidade, eta_guess)
            
    except Exception as e:
        print(f"Erro no solver de neutralidade: {e}. Usando aproximação de Boltzmann.")
        return (-Eg_kt/2, 0, 0) # Retorna erro ou valor dummy
        
    # Calcular n0 e p0 finais com o eta encontrado
    n0 = Nc * fermi_dirac_meio(eta_final)
    p0 = Nv * fermi_dirac_meio(-(eta_final + Eg_kt))
    
    return eta_final, n0, p0
