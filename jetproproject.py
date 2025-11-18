import math
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize


######################## Base Component Model #############################
class component:
    def __init__(self, gamma = 1.4, p0in = 101325, T0in = 288.15):
        self.gamma = gamma
        self.p0in = p0in
        self.T0in = T0in

    def calc_p(self, p0):
        return p0 * (1 / 1 / (1 + ((self.gamma-1) * self.M ** 2) / 2)) ** (- self.gamma / (self.gamma - 1))

    def calc_T(self, T0):
        return T0 * (1 / (1 + ((self.gamma-1) * self.M ** 2) / 2))
    
    def calc_cp(self):
        return (self.gamma * R) / (self.gamma - 1)
    
    def connect(self, previous):
        self.p0in = previous.p0out
        self.T0in = previous.T0out
        self.mdotin = previous.mdotout
    
    def shaft_connection(self, connection): 
        self.Win = connection.Wout

############################################################################

######################## Individual Components #############################
'''
Design Parameters:
    ambient pressure (pa)
    ambient temperature (ta)
    fuel storage pressure (pf)
    flight mach number (Minf)
    fan stagnation pressure ratio (Prf)
    compressor stagnation pressure ratio (Prc)
    combustor fuel air ratio (f)
    afterburner fuel air ratio (fab)
    bypass ratio (beta)
    bleed ratio (b)
'''

'''
Flow Properties:
    average specific heat ratios (gamma)
    molecular weight (mw)
    adiabatic efficiency (eta)
    diffuser pressure recovery (rd)
    polytropic efficiency (etap)
    combustor efficiency (etab)
    afterburner efficiency (etaab)
    combustor stagnation pressure ratio (Prb)
    afterburner stagnation pressure ratio (Prab)
    fuel heating value (deltahr)
    fuel density (rhof)
    specific drag loss (deltad)
    pressure loss function for nozzle mixer (Prnm)
'''

'''
Constraints:
    Main burner temp limit (Tmax)
    Afterburner temp limit (Tabmax)
    Max allowed bleed fraction (bmax)
'''

'''
Outputs:
    air speed (uinf)
    exit temp (T), per component, stagnation for nonnozzles
    exit pressure (p), per component, stagnation for nonnozzles
    fuel pump exit pressure (pfp)
    power per unit mass core air flow which is ma (w)
    exhaust velocity for core nozzle, fan nozzle, combined nozzle(ue, uef, uec)
    effective specific thrust (tau/ma)
    TSFC
    propulsive, thermal, overall efficiency (etap, etath, etao)
    maximum allowed fuel/air ratios (fmax, fmaxab)
'''

#adiabatic efficiencies
a_eta = {
    "d": 0.92, #diffuser
    "b": 0.99, #burner
    "n": 0.95, #core nozzle
    "fn": 0.97, #fan nozzle
    "cn": 0.95, #combined nozzle
    "p": 0.35, #fuel pump
}

#polytropic efficiencies
p_eta = {
    'f': 0.90, #fan
    'c': 0.90, #compressor
    't': 0.92, #turbine
    'ft': 0.92, #fan turbine
}

#molecular weights + gas constant
mw = 28.8
R = 8314 / mw

#gammas
gamma = {
    'd': 1.4,
    'f': 1.4,
    'c': 1.38,
    'b': 1.33,
    't': 1.33,
    'tm': 1.34,
    'ft': 1.33,
    'ab': 1.32,
    'n': 1.35,
    'fn': 1.4,
    'nm': lambda t: 1.44 - 1.39e-4 * t + 3.57e-8 * t **2,
    'cn': 1.37
}

class diffuser(component):
    def __init__(self, M, pin, Tin, mdotin):
        super().__init__(gamma = gamma['d'], p0in = pin, T0in = Tin)
        self.mdotin = mdotin
        self.M = M
        self.eta = a_eta['d']
        self.pin = pin
        self.Tin = Tin

    @property
    def p0out(self):
        return self.pin * (1 + self.eta * (self.gamma - 1) / 2 * self.M ** 2) ** (self.gamma / (self.gamma - 1))
    @property
    def T0out(self):   
        return self.Tin * (1 + (self.gamma - 1) / 2 * self.M ** 2)
    @property
    def mdotout(self):
        return self.mdotin

class fan(component):
    def __init__(self, p0in, T0in, Pr, beta):
        super().__init__(gamma = gamma['f'], p0in = 101325, T0in = 288.15)
        self.Pr = Pr
        self.beta = beta
        self.p_eta = p_eta['f']

    @property
    def eta(self):
        return (self.Pr ** ((self.gamma - 1) / self.gamma) - 1) / (self.Pr ** ((self.gamma - 1) / (self.gamma * self.p_eta)) - 1)
    @property
    def p0out(self):
        a = self.p0in * self.Pr
    @property
    def T0out(self):
        return self.T0in * (1 + (1 / self.eta) * ((self.Pr) ** ((self.gamma - 1) / self.gamma) - 1))
    @property
    def mdotcore(self):
        return self.mdotin / (self.beta + 1)
    @property
    def mdotoutbypass(self):
        return self.mdotcore * self.beta
    @property
    def mdotout(self):
        return self.mdotin
    @property
    def wdotin(self):
        return self.mdotin * self.calc_cp() * (self.T0out - self.T0in)


class compressor(component):
    def __init__(self, p0in, T0in, Pr, beta):     
        super().__init__(gamma = gamma['f'], p0in = p0in, T0in = T0in)
        self.Pr = Pr
        self.p_eta = p_eta['c']

    @property
    def eta(self):
        self.eta = (self.Pr ** ((self.gamma - 1) / self.gamma) - 1) / (self.Pr ** ((self.gamma - 1) / (self.gamma * self.p_eta)) - 1)
    @property
    def p0out(self):
        return self.p0in * Pr
    @property
    def T0out(self):
        return self.T0in * (1 + (1 / self.eta) * ((self.Pr) ** ((self.gamma - 1) / self.gamma) - 1))
    @property
    def mdotout(self):
        return self.mdotin
    @property
    def wdotin(self):
        return self.mdotin * self.calc_cp() * (self.T0out - self.T0in)



class fuel_pump(component):
    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):   
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)
        


class combustor(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)


class turbine(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)


class fan_turbine(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)


class afterburner(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)


class core_nozzle(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)


class fan_nozzle(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)


class combined_nozzle(component):

    def __init__(self, gamma = 1.4, M = 0, pin = 101325, Tin = 288.15, p0in = 101325, T0in = 288.15, Pr = 1, mdotin = 10):
        
        super().__init__(gamma, M, pin, Tin, p0in, T0in, Pr, mdotin)
############################################################################

########################## Main Engine Clas ################################
class turbofan():

    def __init__(self, Ta, pa, Minf):
        self.diffuser = diffuser(10, 11, 12, 10)
        self.bypass_fan = fan(1, 2, 3, 4)
        self.compressor = compressor(1, 2, 3, 4)
        # self.fuel_pump = fuel_pump()
        # self.combustor = combustor()
        # self.turbine = turbine()
        # self.fan_turbine = fan_turbine()
        # self.afterburner = afterburner()
        # self.core_nozzle = core_nozzle()
        # self.fan_nozzle = fan_nozzle()
        # self.combined_nozzle = combined_nozzle()

    def update_connections(self):
        self.bypass_fan.connect(self.diffuser)
        self.compressor.connect(self.bypass_fan)
        # self.fuel_pump.connect(self.compressor)
        # self.combustor.connect(self.fuel_pump)
        # self.turbine.connect(self.combustor)
        # self.fan_turbine.connect(self.turbine)
        # self.afterburner.connect(self.fan_turbine)
        # self.core_nozzle.connect(self.afterburner)
        # self.fan_nozzle.connect(self.core_nozzle)
        # self.combined_nozzle.connect(self.fan_nozzle)


    def thrust(self):

        self.update_connections()
        return self.bypass_fan.mdotout
fan1 = turbofan(1, 2, 3)
print(fan1.thrust())