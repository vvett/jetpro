import math
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize
from scipy import integrate


######################## Base Component Model #############################
class component:
    def __init__(self, gamma = 1.4):
        self.gamma = gamma

    @property
    def cp(self):
        return (self.gamma * R) / (self.gamma - 1)
    def core_connect(self, split):
        self.p0in = split.p0outcore
        self.T0in = split.T0outcore
        self.mdotincore = split.mdotoutcore
    def bypass_connect(self, split):
        self.p0in = split.p0outbypass
        self.T0in = split.T0outbypass
        self.mdotinbypass = split.mdotoutbypass  
    def shaft_connection(self, connection): # turbine.shaft_connection(pump)
        self.wdotout = connection.wdotin
    def double_shaft_connection(self, connection1, connection2): # turbine.shaft_connection(pump1, pump2)
        self.wdotout = connection1.wdotin + connection2.wdotin
    def mix(self, core, bypass):
        self.p0incore = core.p0outcore
        self.T0incore = core.T0outcore
        self.mdotincore = core.mdotoutcore
        self.p0inbypass = bypass.p0outbypass
        self.T0inbypass = bypass.T0outbypass
        self.mdotinbypass = bypass.mdotoutbypass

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
    'ab': 0.96, #afterburner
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
    'cn': 1.37,
}

#Burner Pressure Ratios
c_Pr = {
    'b': 0.98, #main combustor
    'ab': 0.97, #afterburner
}

#fuel properties
fuel = {
    'q': 45e6,
    'rho': 780,
}

class diffuser(component):
    def __init__(self, M, pin, Tin, mdotincore):
        super().__init__(gamma = gamma['d'])
        self.mdotincore = mdotincore
        self.pin = pin
        self.Tin = Tin
        self.M = M
        self.eta = a_eta['d']

    @property
    def p0outcore(self):
        if self.M < 1:
            rd = 1
        elif self.M >= 1:
            rd = 1 - 0.075 * (self.M - 1) ** 1.35

        return rd * self.pin * (1 + self.eta * (self.gamma - 1) / 2 * self.M ** 2) ** (self.gamma / (self.gamma - 1))
    @property
    def T0outcore(self):   
        return self.Tin * (1 + (self.gamma - 1) / 2 * self.M ** 2)
    @property
    def mdotoutcore(self):
        return self.mdotincore

class fan(component):
    def __init__(self, Pr, beta, M, pa):
        super().__init__(gamma = gamma['f'])
        self.Pr = Pr
        self.beta = beta
        self.p_eta = p_eta['f']
        self.M = M
        self.pa = pa

    @property
    def eta(self):
        return (self.Pr ** ((self.gamma - 1) / self.gamma) - 1) / (self.Pr ** ((self.gamma - 1) / (self.gamma * self.p_eta)) - 1)
    @property
    def p0outcore(self):
        return self.p0in * self.Pr
    @property
    def T0outcore(self):
        return self.T0in * (1 + (1 / self.eta) * ((self.Pr) ** ((self.gamma - 1) / self.gamma) - 1))
    @property
    def p0outbypass(self):
        return self.p0outcore
    @property
    def T0outbypass(self):
        return self.T0outcore
    @property
    def mdotoutcore(self):
        return self.mdotincore / (self.beta + 1)
    @property
    def mdotoutbypass(self):
        return self.mdotincore - self.mdotoutcore
    @property
    def wdotin(self):
        return self.mdotincore * self.cp * (self.T0outcore - self.T0in)
    @property
    def drag(self):
        Cbeta = 0.245
        return Cbeta * self.M ** 2 *  (self.pa / 101325.15) * self.beta ** 1.5

class compressor(component):
    def __init__(self, Pr, b):     
        super().__init__(gamma = gamma['c'])
        self.Pr = Pr
        self.p_eta = p_eta['c']
        self.b = b

    @property
    def eta(self):
        return (self.Pr ** ((self.gamma - 1) / self.gamma) - 1) / (self.Pr ** ((self.gamma - 1) / (self.gamma * self.p_eta)) - 1)
    @property
    def p0outcore(self):
        return self.p0in * self.Pr
    @property
    def T0outcore(self):
        return self.T0in * (1 + (1 / self.eta) * ((self.Pr) ** ((self.gamma - 1) / self.gamma) - 1))
    @property
    def p0outbypass(self):
        return self.p0outcore
    @property
    def T0outbypass(self):
        return self.T0outcore
    @property
    def mdotoutcore(self):
        return self.mdotincore - self.mdotoutbypass
    @property
    def mdotoutbypass(self):
        return self.mdotincore * self.b
    @property
    def wdotin(self):
        return self.mdotincore   * self.cp * (self.T0outcore - self.T0in)
    @property
    def Tmax(self):
        self.b = max(self.b, 0)
        return 1300 + 700 * math.sqrt(self.b / 0.12)

class fuel_pump:
    def __init__(self):
        self.rhof = fuel['rho']
        self.p0in = 104000
        self.eta = a_eta['p']
        self.dpinj = 550000

    @property
    def wdotin(self):
        return self.mdotincore * (self.p0pump - self.p0in) / (self.rhof * self.eta)
    @property
    def dp(self):
        return self.p0out - self.p0in
    @property
    def p0pump(self):
        return self.p0out

class combustor(component):
    def __init__(self, f, b):     
        super().__init__(gamma = gamma['b'])
        self.f = f
        self.Pr = c_Pr['b']
        self.q = fuel['q']
        self.eta = a_eta['b']
        self.b = b
    
    @property
    def mdotf(self):
        mdotcompressor = self.mdotincore / 1 / (1 - self.b)
        return mdotcompressor * self.f
    @property
    def p0outcore(self):
        return self.Pr * self.p0in
    @property
    def T0outcore(self):
        return (self.mdotf * self.q * self.eta + self.T0in * self.cp * self.mdotincore) / (self.mdotoutcore * self.cp)
    @property
    def mdotoutcore(self):
        return self.mdotincore + self.mdotf
    @property
    def fmax(self):
        return self.cp * (self.Tmax - self.T0in) / (self.eta * self.q - self.cp * self.Tmax)
    @property
    def Tmax(self):
        return 1300 + 700 * math.sqrt(self.b / 0.12)

class turbine(component):
    def __init__(self):     
        super().__init__(gamma = gamma['t'])
        self.p_eta = p_eta['t']

    @property
    def mdotoutcore(self):
        return self.mdotincore
    @property
    def T0outcore(self):
        return (self.T0in * self.cp * self.mdotincore - (self.wdotout)) / (self.cp * self.mdotincore)
    @property
    def p0outcore(self):
        self.Tr = self.T0outcore / self.T0in
        self.Pr = (1 - (1 - self.Tr) / self.eta) ** (self.gamma / (self.gamma - 1))
        return self.p0in * self.Pr
    @property
    def eta(self):
        self.Tr = self.T0outcore / self.T0in
        return (self.Tr - 1) / (self.Tr ** (1 / self.p_eta) - 1)

class turbine_mixer(component):
    def __init__(self):     
        super().__init__(gamma = gamma['tm'])

    @property
    def mdotoutcore(self):
        return self.mdotincore + self.mdotinbypass
    @property
    def T0outcore(self):
        return (self.mdotincore * self.T0incore + self.mdotinbypass * self.T0inbypass) / self.mdotoutcore
    @property
    def p0outcore(self):
        return (self.p0incore) ** (self.mdotincore / self.mdotoutcore) * (self.p0incore) ** (self.mdotinbypass / self.mdotoutcore) * (self.T0outcore / ((self.T0incore) ** (self.mdotincore / self.mdotoutcore) * (self.T0inbypass) ** (self.mdotinbypass / self.mdotoutcore))) ** (self.gamma / (self.gamma - 1))

class fan_turbine(component):
    def __init__(self):     
        super().__init__(gamma = gamma['ft'])
        self.p_eta = p_eta['ft']

    @property
    def mdotoutcore(self):
        return self.mdotincore
    @property
    def T0outcore(self):
        return (self.T0in * self.cp * self.mdotincore - (self.wdotout)) / (self.cp * self.mdotincore)
    @property
    def p0outcore(self):
        self.Tr = self.T0outcore / self.T0in
        self.Pr = (1 - (1 - self.Tr) / self.eta) ** (self.gamma / (self.gamma - 1))
        return self.p0in * self.Pr
    @property
    def eta(self):
        self.Tr = self.T0outcore / self.T0in
        return (self.Tr - 1) / (self.Tr ** (1 / self.p_eta) - 1)

class afterburner(component):
    def __init__(self, fab, fb):     
        super().__init__(gamma = gamma['ab'])
        self.fab = fab
        self.Pr = c_Pr['ab']
        self.q = fuel['q']
        self.eta = a_eta['ab']
        self.fb = fb

    @property
    def mdotfab(self):
        mdotcompressor = self.mdotincore / (1 + self.fb)
        return mdotcompressor * self.fab
    @property
    def p0outcore(self):
        return self.Pr * self.p0in
    @property
    def T0outcore(self):
        return (self.mdotfab * self.q * self.eta + self.T0in * self.cp * self.mdotincore) / (self.mdotoutcore * self.cp)
    @property
    def mdotoutcore(self):
        return self.mdotincore + self.mdotfab
    @property
    def fmax(self):
        return self.cp * (1 + self.fb) * (2200 - self.T0in) / (self.eta * self.q - self.cp * 2200)


class core_nozzle(component):
    def __init__(self, pa):
        super().__init__(gamma = gamma['n'])
        self.eta = a_eta['n']
        self.pa = pa

    @property
    def mdotout(self):
        return self.mdotincore
    @property
    def Tout(self):
        return self.T0in * (1- self.eta *(1 - (self.pa / self.p0in) ** ((self.gamma - 1) / self.gamma)))
    @property
    def uout(self):
        return math.sqrt(2 * self.cp * (self.T0in - self.Tout))
    @property
    def pout(self):
        return self.pa

class fan_nozzle(component):
    def __init__(self, pa):
        super().__init__(gamma = gamma['fn'])
        self.pa = pa
        self.eta = a_eta['fn']
    @property
    def mdotout(self):
        return self.mdotincore
    @property
    def Tout(self):
        return self.T0incore * (1 - self.eta *(1 - (self.pa / self.p0incore) ** ((self.gamma - 1) / self.gamma)))
    @property
    def uout(self):
        return math.sqrt(2 * self.cp * (self.T0incore - self.Tout))
    @property
    def pout(self):
        return self.pa

class nozzle_mixer(component):
    def __init__(self):     
        super().__init__(gamma = gamma['nm'](1000))
        (self.gamma * R) / (self.gamma - 1)
        self.Pr = 0.8

    @property
    def mdotoutcore(self):
        return self.mdotincore + self.mdotinbypass
    @property
    def T0outcore(self):
        T0  = (self.mdotincore * self.T0incore + self.mdotinbypass * self.T0inbypass) / self.mdotoutcore
        self.gamma = gamma['nm'](T0)
        return T0
    @property
    def p0outcore(self):
        p0_lossless = (self.p0incore) ** (self.mdotincore / self.mdotoutcore) * (self.p0inbypass) ** (self.mdotinbypass / self.mdotoutcore) * (self.T0outcore / ((self.T0incore) ** (self.mdotincore / self.mdotoutcore) * (self.T0inbypass) ** (self.mdotinbypass / self.mdotoutcore))) ** (self.gamma / (self.gamma - 1))
        return self.Pr * p0_lossless

class combined_nozzle(component):

    def __init__(self, pa):
        super().__init__(gamma = gamma['cn'])
        self.eta = a_eta['cn']
        self.pa = pa

    @property
    def mdotout(self):
        return self.mdotincore
    @property
    def Tout(self):
        return self.T0in * (1- self.eta *(1 - (self.pa / self.p0in) ** ((self.gamma - 1) / self.gamma)))
    @property
    def uout(self):
        #print(self.T0in-self.Tout)
        return math.sqrt(2 * self.cp * (self.T0in - self.Tout))
    @property
    def pout(self):
        return self.pa
############################################################################

##########################  Turbofan Class ################################
class turbofan():

    def __init__(self, Ta, pa, Minf, Prc, Prf, beta, b, fb, fab, mdot):
        self.diffuser = diffuser(Minf, pa, Ta, mdot)
        self.bypass_fan = fan(Prf, beta, Minf, pa)
        self.compressor = compressor(Prc, b)
        self.combustor = combustor(fb, b)
        self.turbine = turbine()
        self.turbine_mixer = turbine_mixer()
        self.fan_turbine = fan_turbine()
        self.afterburner = afterburner(fab, fb)
        self.nozzle_mixer = nozzle_mixer()
        self.fan_nozzle = fan_nozzle(pa)
        self.core_nozzle = core_nozzle(pa)
        self.fuel_pump = fuel_pump()
        self.nozzle = combined_nozzle(pa)

        self.fab = fab
        self.fb = fb
        self.u = Minf * (1.4 * R * Ta) ** 0.5
        self.mdot = mdot
        self.Minf = Minf
        self.Ta = Ta
        self.beta = beta
        self.Prc = Prc
        self.Prf = Prf
        self.Pa = pa

    def refresh(self):
        self.bypass_fan.core_connect(self.diffuser)
        self.compressor.core_connect(self.bypass_fan)
        self.fan_nozzle.bypass_connect(self.compressor)
        self.combustor.core_connect(self.compressor)
        self.fuel_pump.p0out = self.compressor.p0outcore
        self.fuel_pump.mdotincore = self.combustor.mdotf 
        self.turbine.double_shaft_connection(self.compressor, self.fuel_pump)
        self.turbine.core_connect(self.combustor)
        self.turbine_mixer.mix(self.turbine, self.compressor)
        self.fan_turbine.shaft_connection(self.bypass_fan)
        self.fan_turbine.core_connect(self.turbine_mixer)
        self.afterburner.core_connect(self.fan_turbine)
        self.nozzle_mixer.mix(self.afterburner, self.bypass_fan)
        self.nozzle.core_connect(self.nozzle_mixer)

    def output(self):
        self.refresh()
        print(f"T2: {self.diffuser.T0outcore}")
        print(f"p2: {self.diffuser.p0outcore}")
        print(f"mdotout2: {self.diffuser.mdotoutcore}")
        print("------------------------------")

        print(f"T3f: {self.bypass_fan.T0outcore}")
        print(f"p3f: {self.bypass_fan.p0outcore}")
        print(f"mdotout3f (core): {self.bypass_fan.mdotoutcore}")
        print(f"mdotout3f (bypass): {self.bypass_fan.mdotoutbypass}")
        print("------------------------------")

        print(f"T3: {self.compressor.T0outcore}")
        print(f"p3: {self.compressor.p0outcore}")
        print(f"mdotout3 (core): {self.compressor.mdotoutcore}")
        print(f"mdotout3 (bypass): {self.compressor.mdotoutbypass}")
        print(f"wdotinfan: {self.compressor.wdotin}")
        print("------------------------------")

        print("------------------------------")
        print("Ppump: ", self.fuel_pump.p0pump)
        print("------------------------------")

        print(f"T4: {self.combustor.T0outcore}")
        print(f"p4: {self.combustor.p0outcore}")
        print(f"mdotout4: {self.combustor.mdotoutcore}")
        print("------------------------------")

        print(f"T51: {self.turbine.T0outcore}")
        print(f"p51: {self.turbine.p0outcore}")
        print(f"mdotout51: {self.turbine.mdotoutcore}")
        print(f"wdotoutturbine: {self.turbine.wdotout}")
        print("------------------------------")

        print(f"T5m: {self.turbine_mixer.T0outcore}")
        print(f"p5m: {self.turbine_mixer.p0outcore}")
        print(f"mdotout5m: {self.turbine_mixer.mdotoutcore}")
        print("------------------------------")

        print(f"T52: {self.fan_turbine.T0outcore}")
        print(f"p52: {self.fan_turbine.p0outcore}")
        print(f"mdotout2: {self.fan_turbine.mdotoutcore}")
        print("------------------------------")

        print(f"T6: {self.afterburner.T0outcore}")
        print(f"p6: {self.afterburner.p0outcore}")
        print(f"mdotout6: {self.afterburner.mdotoutcore}")
        print("------------------------------")

        print(f"T7: {self.nozzle_mixer.T0outcore}")
        print(f"p7: {self.nozzle_mixer.p0outcore}")
        print(f"mdotout7: {self.nozzle_mixer.mdotoutcore}")
        print("------------------------------")

        print(f"Tec: {self.nozzle.Tout}")
        print(f"pec: {self.nozzle.pout}")
        print(f"mdotoutec: {self.nozzle.mdotout}")
        print(f"Exit Veolcity: {self.nozzle.uout}")
        print("------------------------------")

    def thrust(self):

        self.refresh()

        self.u_inf = self.Minf * math.sqrt(1.4 * self.Ta * R)
        taucore = 0.001 * (self.nozzle.mdotout * self.nozzle.uout - self.u_inf * self.diffuser.mdotoutcore) / self.compressor.mdotincore - self.bypass_fan.drag
        if np.isnan(taucore):
            return 1e9

        return taucore
    
    def tsfc(self):
        self.refresh()
        return 1 / self.thrust() * (self.fb + self.fab)

    def eta_0(self):
        self.refresh()
        return self.Minf * math.sqrt(1.4 * self.Ta * R) / self.tsfc() / 45000 * 100
        
    def eta_th(self):
        self.refresh()
        self.u_inf = self.Minf * math.sqrt(1.4 * self.Ta * R)
        return ((1 + self.fb + self.fab) * self.nozzle.uout ** 2 - self.u_inf ** 2) / ((self.fb + self.fab) * 45000000) * 100

    def eta_p(self):
        self.refresh()
        return 100 * self.eta_0() / self.eta_th()

    '''
    def optimize_tsfc(self, n):
        def set_vars(x):
            Prc, Prf, beta, b, fb, fab = x

            self.compressor.Pr = Prc
            self.bypass_fan.Pr = Prf
            self.bypass_fan.beta = beta
            self.compressor.b = b
            self.combustor.b = b
            self.combustor.f = fb
            self.afterburner.fab = fab

            self.b = b
            self.fb = fb
            self.fab = fab

        def objective(x):
            set_vars(x)
            v = self.tsfc()
            if np.isnan(v):
                return 1e9
            return v

        lb = [  1.1, 1.1, 0.01, 0.00, 0.00, 0.0]
        ub = [100.0, 1.5, 8.0, 0.12, 0.3, 0.3 ]
        bounds = optimize.Bounds(lb, ub)

        def c_p0in(x):
            set_vars(x)
            self.refresh()
            v = self.nozzle.p0in
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc = optimize.NonlinearConstraint(c_p0in, 200000, np.inf)

        def c_prc(x):
            Prc, Prf, *_ = x
            v = 60/Prf - Prc
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc1 = optimize.NonlinearConstraint(c_prc, 0, np.inf)

        def c_afterburner_temp(x):
            set_vars(x)
            self.refresh()
            v = 2200 - self.afterburner.T0outcore
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc2 = optimize.NonlinearConstraint(c_afterburner_temp, 0, np.inf)

        def c_combustor_limit(x):
            set_vars(x)
            self.refresh()
            v = self.compressor.Tmax - self.combustor.T0outcore
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc3 = optimize.NonlinearConstraint(c_combustor_limit, 0, np.inf)

        def c_thrust_g(x):
            #ground conditions
            Tag = 285
            pag = 100000
            Mg = 0

            v = turbofan(Tag, pag, Mg, x[0], x[1], x[2], x[3], x[4], x[5], 1).thrust()
            # if not np.isnan(v):
            #     return 1e9
            return v
        nlc4 = optimize.NonlinearConstraint(c_thrust_g, 2.8 - 1e-2, 2.8 + 1e-2)

        def c_thrust_c(x):
            #cruise conditions
            Tac = 220
            pac = 29000
            Mc = 0.86

            v = turbofan(Tac, pac, Mc, x[0], x[1], x[2], x[3], x[4], x[5], 1).thrust()
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc5 = optimize.NonlinearConstraint(c_thrust_c, 0.86 - 1e-2, 0.86 + 1e-2)

        def c_thrust_g_off(x):
            #ground conditions
            Tag = 285
            pag = 100000
            Mg = 0

            temp = turbofan(Tag, pag, Mg, x[0], x[1], x[2], x[3], x[4], x[5], 1)
            temp2 = temp.optimize_thrust_designed(2.8)
            # temp2.constr_violation
            temp2 = temp2.x
            temp = turbofan(Tag, pag, Mg, x[0], x[1], x[2], temp2[3], temp2[4], temp2[5], 1)
            return temp.thrust()
        nlc6 = optimize.NonlinearConstraint(c_thrust_g_off, 2.8 - 1e-2, 2.8 + 1e-2)

        def c_thrust_c_off(x):
            #cruise conditions
            Tac = 220
            pac = 29000
            Mc = 0.86

            temp = turbofan(Tac, pac, Mc, x[0], x[1], x[2], x[3], x[4], x[5], 1)
            temp2 = temp.optimize_thrust_designed(0.86)
            return temp2.constr_violation
        nlc7 = optimize.NonlinearConstraint(c_thrust_c_off, -1e-3, 1e-3)
        x0 = np.array([27.813472010749678, 1.4911611287891198, 2.0920179810863115, 0.027182242957514813, 0.0200901040204919, 0])

        if n == 0:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3, nlc4], options={'verbose': 3})
        elif n == 1:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3,nlc5], options={'verbose': 3})
        elif n == 2:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3, nlc4, nlc7], options={'verbose': 3})
        else:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3, nlc5, nlc6], options={'maxiter': 50000, 'verbose': 3})

        print(np.array([["Prc","Prf","beta","b","fb","fab"], result.x]))
        return result.x
    '''
    def optimize_tsfc(self, n):
        self.fanc = turbofan(Tac, pac, Mc, 1.1, 1.1, 0.1, 0.1, 0.01, 0.01, 0.01)
        self.fang = turbofan(Tag, pag, Mg, 1.1, 1.1, 0.1, 0.1, 0.01, 0.01, 0.01)

        def set_vars(x):
            self.fanc = turbofan(Tac, pac, Mc, x[0], x[1], x[2], x[3], x[4], x[5], 1)
            self.fang = turbofan(Tag, pag, Mg, x[0], x[1], x[2], x[6], x[7], x[8], 1)
            self.fanc.refresh()
            self.fang.refresh()

        def objective(x):
            set_vars(x)
            v = 0.1 * self.fanc.tsfc() + 10 * (self.fanc.thrust() - 0.86) ** 2 + 10 * (self.fang.thrust() - 2.8) ** 2
            #v = 0.1 * self.fang.tsfc() + 10 * (self.fang.thrust() - 2.8) ** 2
            # if np.isnan(v):
            #     return 1e9
            return v

        lb = [  1.1, 1.1, 0.01, 0.001, 0.00, 0.0, 0.001, 0.00, 0.0]
        ub = [60.0, 1.5, 8.0, 0.12, 0.3, 0.3, 0.12, 0.3, 0.3]
        bounds = optimize.Bounds(lb, ub)

        def c_p0in(x):
            set_vars(x)
            self.refresh()
            v = self.fang.nozzle.p0in
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc = optimize.NonlinearConstraint(c_p0in, 200000, np.inf)

        def c_prc(x):
            Prc, Prf, *_ = x
            v = 60/Prf - Prc
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc1 = optimize.NonlinearConstraint(c_prc, 0, np.inf)

        def c_afterburner_temp_c(x):
            set_vars(x)
            self.fanc.refresh()
            v = 2200 - self.fanc.afterburner.T0outcore
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc2 = optimize.NonlinearConstraint(c_afterburner_temp_c, 0, np.inf)

        def c_combustor_limit_c(x):
            set_vars(x)
            self.fanc.refresh()
            v = self.compressor.Tmax - self.fanc.combustor.T0outcore
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc3 = optimize.NonlinearConstraint(c_combustor_limit_c, 0, np.inf)

        def c_afterburner_temp_g(x):
            set_vars(x)
            self.fang.refresh()
            v = 2200 - self.fang.afterburner.T0outcore
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc4 = optimize.NonlinearConstraint(c_afterburner_temp_g, 0, np.inf)

        def c_combustor_limit_g(x):
            set_vars(x)
            self.fang.refresh()
            v = self.fang.compressor.Tmax - self.fang.combustor.T0outcore
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc5 = optimize.NonlinearConstraint(c_combustor_limit_g, 0, np.inf)

        def c_thrust_g(x):
            set_vars(x)
            self.fang.refresh()
            v = self.fang.thrust()
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc6 = optimize.NonlinearConstraint(c_thrust_g, 2.8-1e-6, 2.8+1e-6)

        x0 = np.array([54.493188344249354, 1.1004610640223358, 6.335952254772389, 0.060056826343795736, 0.15018135221129203, 0.14970938932357802, 0.10606874730824893, 0.02360733810851315, 3.0688250814631004e-06])

        if n == 0:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc4, nlc5], options={'maxiter': 50000, 'verbose': 3})
        elif n == 1:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3,nlc5], options={'verbose': 3})
        elif n == 2:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3, nlc4, nlc7], options={'verbose': 3})
        else:
            result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc, nlc1, nlc2, nlc3, nlc4, nlc5], options={'maxiter': 100000, 'verbose': 3})

        print(np.array([["Prc","Prf","beta","b","fb","fab", "bg", "fbg", "fabg"], result.x]))
        return result.x

    def optimize_thrust_designed(self):
        def set_vars(x):
            b, fb, fab = x      

            self.compressor.b = b
            self.combustor.b = b
            self.combustor.f = fb
            self.afterburner.fab = fab

            self.b = b
            self.fb = fb
            self.fab = fab

        def objective(x):
            fex = turbofan(self.Ta, self.Pa, self.Minf, self.Prc, self.Prf, self.beta, x[0], x[1], x[2], 1)
            return -fex.thrust()

        lb = [0.0, 0.00, 0.00]
        ub = [0.12, 0.5, 0.5]
        bounds = optimize.Bounds(lb, ub)


        def c_afterburner_temp(x):
            set_vars(x)
            self.refresh()
            return 2200 - self.afterburner.T0outcore
        nlc2 = optimize.NonlinearConstraint(c_afterburner_temp, 0, np.inf)

        def c_combustor_limit(x):
            set_vars(x)
            self.refresh()
            return self.compressor.Tmax - self.combustor.T0outcore
        nlc3 = optimize.NonlinearConstraint(c_combustor_limit, 0, np.inf)

        x0 = np.array([self.compressor.b, self.fb, self.fab])

        result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc2, nlc3], options={'verbose': 3})

        #print(np.array([["b","fb","fab"], result.x]))
        return result


########################## Turbojet Class ################################
class turbojet():

    def __init__(self, Ta, pa, Minf, Prc, b, fb, fab, mdot):
        self.diffuser = diffuser(Minf, pa, Ta, mdot)
        self.compressor = compressor(Prc, b)
        self.combustor = combustor(fb, b)
        self.turbine = turbine()
        self.turbine_mixer = turbine_mixer()
        self.fan_turbine = fan_turbine()
        self.afterburner = afterburner(fab, fb)
        self.nozzle_mixer = nozzle_mixer()
        self.fan_nozzle = fan_nozzle(pa)
        self.core_nozzle = core_nozzle(pa)
        self.fuel_pump = fuel_pump()
        self.nozzle = core_nozzle(pa)

        self.fab = fab
        self.fb = fb
        self.u = Minf * (1.4 * R * Ta) ** 0.5
        self.mdot = mdot
        self.Minf = Minf
        self.Ta = Ta

    def refresh(self):
        self.compressor.core_connect(self.diffuser)
        self.fan_nozzle.bypass_connect(self.compressor)
        self.combustor.core_connect(self.compressor)
        self.fuel_pump.p0out = self.compressor.p0outcore
        self.fuel_pump.mdotincore = self.combustor.mdotf 
        self.turbine.double_shaft_connection(self.compressor, self.fuel_pump)
        self.turbine.core_connect(self.combustor)
        self.turbine_mixer.mix(self.turbine, self.compressor)
        self.afterburner.core_connect(self.turbine_mixer)
        self.nozzle.core_connect(self.afterburner)

    def output(self):
        self.refresh()
        print(f"T2: {self.diffuser.T0outcore}")
        print(f"p2: {self.diffuser.p0outcore}")
        print(f"mdotout2: {self.diffuser.mdotoutcore}")
        print("------------------------------")

        print(f"T3: {self.compressor.T0outcore}")
        print(f"p3: {self.compressor.p0outcore}")
        print(f"mdotout3 (core): {self.compressor.mdotoutcore}")
        print(f"mdotout3 (bypass): {self.compressor.mdotoutbypass}")
        print(f"wdotinfan: {self.compressor.wdotin}")
        print("------------------------------")

        print("------------------------------")
        print("Ppump: ", self.fuel_pump.p0pump)
        print("------------------------------")

        print(f"T4: {self.combustor.T0outcore}")
        print(f"p4: {self.combustor.p0outcore}")
        print(f"mdotout4: {self.combustor.mdotoutcore}")
        print("------------------------------")

        print(f"T51: {self.turbine.T0outcore}")
        print(f"p51: {self.turbine.p0outcore}")
        print(f"mdotout51: {self.turbine.mdotoutcore}")
        print(f"wdotoutturbine: {self.turbine.wdotout}")
        print("------------------------------")

        print(f"T5m: {self.turbine_mixer.T0outcore}")
        print(f"p5m: {self.turbine_mixer.p0outcore}")
        print(f"mdotout5m: {self.turbine_mixer.mdotoutcore}")
        print("------------------------------")

        print(f"T6: {self.afterburner.T0outcore}")
        print(f"p6: {self.afterburner.p0outcore}")
        print(f"mdotout6: {self.afterburner.mdotoutcore}")
        print("------------------------------")

        print(f"Tec: {self.nozzle.Tout}")
        print(f"pec: {self.nozzle.pout}")
        print(f"mdotoutec: {self.nozzle.mdotout}")
        print(f"Exit Veolcity: {self.nozzle.uout}")
        print("------------------------------")

    def thrust(self):

        self.refresh()

        self.u_inf = self.Minf * math.sqrt(1.4 * self.Ta * R)
        taucore = 0.001 * (self.nozzle.mdotout * self.nozzle.uout - self.u_inf * self.diffuser.mdotoutcore) / self.compressor.mdotincore

        return taucore
    
    def tsfc(self):
        self.refresh()
        return (self.fb + self.fab) / (self.thrust())

    def eta_0(self):
        self.refresh()
        return self.Minf * math.sqrt(1.4 * self.Ta * R)  / (self.tsfc() * 45000) * 100
        
    def eta_th(self):
        self.refresh()
        self.u = self.Minf * math.sqrt(1.4 * self.Ta * R)
        return (0.5 * (1 + self.fb + self.fab) * self.nozzle.uout ** 2 - 0.5 * self.u ** 2) / ((self.fb + self.fab) * 45000000) * 100

    def eta_p(self):
        self.refresh()
        return 100 * self.eta_0() / self.eta_th()

    def optimize_tsfc(self):
        def set_vars(x):
            Prc, b, fb, fab = x

            self.compressor.Pr = Prc

            self.compressor.b = b
            self.combustor.b = b
            self.combustor.f = fb
            self.afterburner.fab = fab

            self.b = b
            self.fb = fb
            self.fab = fab

        def objective(x):
            set_vars(x)
            return self.tsfc()

        lb = [1.01, 0.01, 0.0, 0.0 ]
        ub = [60, 0.12, 0.3, 0.3 ]
        bounds = optimize.Bounds(lb, ub)

        def c_afterburner_temp(x):
            set_vars(x)
            self.refresh()
            return 2200 - self.afterburner.T0outcore
        nlc2 = optimize.NonlinearConstraint(c_afterburner_temp, 0, np.inf)

        def c_combustor_limit(x):
            set_vars(x)
            self.refresh()
            return self.compressor.Tmax - self.combustor.T0outcore
        nlc3 = optimize.NonlinearConstraint(c_combustor_limit, 0, np.inf)

        def c_thrust_c(x):
            #cruise conditions
            Tac = 220
            pac = 29000
            Mc = 0.86

            v = turbojet(Tac, pac, Mc, x[0], x[1], x[2], x[3], 1).thrust()
            # if np.isnan(v):
            #     return 1e9
            return v
        nlc4 = optimize.NonlinearConstraint(c_thrust_c, 0.86 - 1e-6, 0.86 + 1e-6)

        x0 = np.array([1.3, self.compressor.b, self.fb, self.fab])

        result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc2, nlc3, nlc4], options={'maxiter': 20000, 'verbose': 3})

        print(np.array([["Prc", "b","fb","fab"], result.x]))
        return result.x
    
    def optimize_thrust_designed(self):
        def set_vars(x):
            b, fb, fab = x

            self.compressor.b = b
            self.combustor.b = b
            self.combustor.f = fb
            self.afterburner.fb = fb
            self.afterburner.fab = fab

            self.b = b
            self.fb = fb
            self.fab = fab

        def objective(x):
            set_vars(x)
            return -self.thrust()

        lb = [0.01, 0.0, 0.0]
        ub = [0.12, 0.5, 0.5]
        bounds = optimize.Bounds(lb, ub)


        def c_afterburner_temp(x):
            set_vars(x)
            self.refresh()
            return 2200 - self.afterburner.T0outcore
        nlc2 = optimize.NonlinearConstraint(c_afterburner_temp, 0, np.inf)

        def c_combustor_limit(x):
            set_vars(x)
            self.refresh()
            return self.compressor.Tmax - self.combustor.T0outcore
        nlc3 = optimize.NonlinearConstraint(c_combustor_limit, 0, np.inf)

        x0 = np.array([self.compressor.b, self.fb, self.fab])

        result = optimize.minimize(objective, x0, method='trust-constr', bounds=bounds, constraints=[nlc2, nlc3], options={'verbose': 3})

        print(np.array([["b","fb","fab"], result.x]))
        return result.x
##########################################################

##################### Conditions #########################
#ground conditions
Tag = 285
pag = 100000
Mg = 0

#cruise conditions
Tac = 220
pac = 29000
Mc = 0.86

################ Turbofan Design ########################

#fanex = turbofan(220, 10000, 1.5, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)
# print(fanex.eta_p())
# print(fanex.eta_th())
#fanex.refresh()
#print(fanex.eta_0())
'''
fanex = turbofan(220, 10000, 1.5, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)
fang = turbofan(Tag, pag, Mg, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)
fanc = turbofan(Tac, pac, Mc, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)

#x1 = fanex.optimize_thrust()
#x2 = fang.optimize_thrust()
x3 = fanc.optimize_thrust()

fanc = turbofan(Tag, pag, Mg, x3[0], x3[1], x3[2], 0.1, 0.018, 0.010, 1)
x5 = fanc.optimize_thrust_designed()

# opt_fanex = turbofan(220, 10000, 1.5, x1[0], x1[1], x1[2], x1[3], x1[4], x1[5], 1)
# opt_fang = turbofan(Tag, pag, Mg, x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], 1)
# opt_fang_off = turbofan(Tac, pac, Mc, x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], 1)
opt_fanc = turbofan(Tac, pac, Mc, x3[0], x3[1], x3[2], x3[3], x3[4], x3[5], 1)
opt_fanc_off = turbofan(Tag, pag, Mg, x3[0], x3[1], x3[2], x3[3], x3[4], x3[5], 1)
opt_fanc_off_opt = turbofan(Tag, pag, Mg, x3[0], x3[1], x3[2], x5[0], x5[1], x5[2], 1)
opt_fanc_off_opt.refresh()
print(opt_fanc_off_opt.compressor.Tmax, opt_fanc_off_opt.combustor.T0outcore, opt_fanc_off_opt.afterburner.T0outcore)

print("Max Specific Thrust Design Case", opt_fanc.thrust())
print("Max Specific Thrust Off Design Case", opt_fanc_off_opt.thrust())
'''
################ Turbojet Design ########################
# jetex = turbojet(220, 10000, 1.5, 30, 0.1, 0.018, 0.010, 1)
# jetg = turbojet(Tag, pag, Mg, 30, 0.1, 0.018, 0.010, 1)
# jetc = turbojet(Tac, pac, Mc, 30, 0.1, 0.018, 0.010, 1)

#x1 = jetex.optimize_thrust()
#x2 = jetg.optimize_thrust()
# x3 = jetc.optimize_thrust()

# jetc = turbojet(Tag, pag, Mg, x3[0], 0.1, 0.018, 0.010, 1)
# x5 = jetc.optimize_thrust_designed()

# opt_jetex = turbojet(220, 10000, 1.5, x1[0], x1[1], x1[2], x1[3], x1[4], x1[5], 1)
# opt_jetg = turbojet(Tag, pag, Mg, x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], 1)
# opt_jetg_off = turbojet(Tac, pac, Mc, x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], 1)
# opt_jetc = turbojet(Tac, pac, Mc, x3[0], x3[1], x3[2], x3[3], 1)
# opt_jetc_off = turbojet(Tag, pag, Mg, x3[0], x3[1], x3[2], x3[3], 1)
# opt_jetc_off_opt = turbojet(Tag, pag, Mg, x3[0], x5[0], x5[1], x5[2], 1)
# opt_jetc_off_opt.refresh()
# print(opt_jetc_off_opt.afterburner.T0outcore)
# print(opt_jetc_off_opt.combustor.T0outcore)
# print(opt_jetc_off_opt.compressor.Tmax)

# print("Max Specific Thrust Design Case", opt_jetc.thrust())
# print("Max Specific Thrust Off Design Case", opt_jetc_off_opt.thrust())

################### Ground Turbofan, Pt1 ###############################
'''
jetg = turbofan(Tag, pag, Mg, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)
x = jetg.optimize_tsfc(0)
jetg = turbofan(Tag, pag, Mg, x[0], x[1], x[2], x[6], x[7], x[8], 1)
print("Specific Thrust: ", jetg.thrust())
print("TSFC: ", jetg.tsfc())
print("Exchaust Velocity: ", jetg.nozzle.uout)

print("Fuel/Air Ratio (main burner)", x[7])
print("Fuel/Air Ratio (afterburner)", x[8])
print("Max Allowed F/A (Main): ", jetg.combustor.fmax)
print("Max Allowed F/A (AB): ", jetg.afterburner.fmax)

print("Prop Eff: ", jetg.eta_p())
print("Thermal Eff: ", jetg.eta_th())
print("Overall Eff: ", jetg.eta_0())

print("Fuel Pump Required Work: ", jetg.fuel_pump.wdotin)
print("Compressor Required Work: ", jetg.compressor.wdotin)
print("Turbine Output Work: ", jetg.turbine.wdotout)
print("Fan Turbine Output Work: ", jetg.fan_turbine.wdotout)
print("Fan Work: ", jetg.bypass_fan.wdotin)

jetg.output()
print(jetg.compressor.Tmax)
'''
################### CruiseTurbojet, Pt1 ###############################
'''
jetg = turbojet(Tac, pac, Mc, 15, 0.1, 0.018, 0.010, 1)
x = jetg.optimize_tsfc()
jetg = turbojet(Tac, pac, Mc, x[0], x[1], x[2], x[3], 1)
print("Specific Thrust: ", jetg.thrust())
print("TSFC: ", jetg.tsfc())
print("Exchaust Velocity: ", jetg.nozzle.uout)

print("Fuel/Air Ratio (main burner)", x[2])
print("Fuel/Air Ratio (afterburner)", x[3])
print("Max Allowed F/A (Main): ", jetg.combustor.fmax)
print("Max Allowed F/A (AB): ", jetg.afterburner.fmax)

print("Prop Eff: ", jetg.eta_p())
print("Thermal Eff: ", jetg.eta_th())
print("Overall Eff: ", jetg.eta_0())

print("Fuel Pump Required Work: ", jetg.fuel_pump.wdotin)
print("Compressor Required Work: ", jetg.compressor.wdotin)
print("Turbine Output Work: ", jetg.turbine.wdotout)

jetg.output()
print(jetg.compressor.Tmax)
'''

################### Multi Optimized Turbofan, Pt2 ###############################
'''
jetc = turbofan(Tac, pac, Mc, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)
#x = jetc.optimize_tsfc(3)
x =  [52.58351376757653, 1.1221765504492616, 2.963429286993044, 0.04322641866500275, 0.016666720596315708, 0.0013466430029117978, 0.07116643656128055, 0.010496760349990305, 0.0327395008376367]
jetc = turbofan(Tac, pac, Mc, x[0], x[1], x[2], x[3], x[4], x[5], 1)
jetg = turbofan(Tag, pag, Mg, x[0], x[1], x[2], x[6], x[7], x[8], 1)

print('--------------------Ground--------------------------')
print("Specific Thrust Ground: ", jetg.thrust())
print("TSFC Ground: ", jetg.tsfc())
print("Exchaust Velocity Ground: ", jetg.nozzle.uout)

print("Fuel/Air Ratio Ground (main burner)", x[7])
print("Fuel/Air Ratio Ground (afterburner)", x[8])
print("Max Allowed F/A Ground (Main): ", jetg.combustor.fmax)
print("Max Allowed F/A Ground (AB): ", jetg.afterburner.fmax)

print("Ground Prop Eff: ", jetg.eta_p())
print("Ground Thermal Eff: ", jetg.eta_th())
print("Ground Overall Eff: ", jetg.eta_0())

print("Ground Fuel Pump Required Work: ", jetg.fuel_pump.wdotin)
print("Ground Compressor Required Work: ", jetg.compressor.wdotin)
print("Ground Turbine Output Work: ", jetg.turbine.wdotout)
print("Ground Fan Turbine Output Work: ", jetg.fan_turbine.wdotout)
print("Ground Fan Work: ", jetg.bypass_fan.wdotin)

jetg.output()

print('--------------------------Cruise---------------------------------')
print("Specific Thrust Cruise: ", jetc.thrust())
print("TSFC Cruise: ", jetc.tsfc())
print("Exchaust Velocity Cruise: ", jetc.nozzle.uout)

print("Fuel/Air Ratio Cruise (main burner)", x[4])
print("Fuel/Air Ratio Cruise (afterburner)", x[5])
print("Max Allowed F/A Cruise (Main): ", jetc.combustor.fmax)
print("Max Allowed F/A Cruise (AB): ", jetc.afterburner.fmax)

print("Cruise Prop Eff: ", jetc.eta_p())
print("Cruise Thermal Eff: ", jetc.eta_th())
print("Cruise Overall Eff: ", jetc.eta_0())

print("Cruise Fuel Pump Required Work: ", jetc.fuel_pump.wdotin)
print("Cruise Compressor Required Work: ", jetc.compressor.wdotin)
print("Cruise Turbine Output Work: ", jetc.turbine.wdotout)
print("Cruise Fan Turbine Output Work: ", jetc.fan_turbine.wdotout)
print("Cruise Fan Work: ", jetc.bypass_fan.wdotin)

jetc.output()
'''
################### Thrust Maximization Turbofan, Pt 3 ###############################
jetc = turbofan(Tac, pac, Mc, 30, 1.2, 2, 0.1, 0.018, 0.010, 1)
#x = jetc.optimize_tsfc(3)
x =  [52.58351376757653, 1.1221765504492616, 2.963429286993044, 0.04322641866500275, 0.016666720596315708, 0.0013466430029117978, 0.07116643656128055, 0.010496760349990305, 0.0327395008376367]
jetc = turbofan(Tac, pac, Mc, x[0], x[1], x[2], x[3], x[4], x[5], 1)
jetg = turbofan(Tag, pag, Mg, x[0], x[1], x[2], x[6], x[7], x[8], 1)
xc = jetg.optimize_thrust_designed().x
xg = jetg.optimize_thrust_designed().x
jetc = turbofan(Tac, pac, Mc, x[0], x[1], x[2], xc[0], xc[1], xc[2], 1)
jetg = turbofan(Tag, pag, Mg, x[0], x[1], x[2], xg[0], xg[1], xg[2], 1)

print('--------------------Ground--------------------------')
print(xg)
print("Specific Thrust Ground: ", jetg.thrust())
print("TSFC Ground: ", jetg.tsfc())
print("Exchaust Velocity Ground: ", jetg.nozzle.uout)

print("Fuel/Air Ratio Ground (main burner)", xg[1])
print("Fuel/Air Ratio Ground (afterburner)", xg[2])
print("Max Allowed F/A Ground (Main): ", jetg.combustor.fmax)
print("Max Allowed F/A Ground (AB): ", jetg.afterburner.fmax)

print("Ground Prop Eff: ", jetg.eta_p())
print("Ground Thermal Eff: ", jetg.eta_th())
print("Ground Overall Eff: ", jetg.eta_0())

print("Ground Fuel Pump Required Work: ", jetg.fuel_pump.wdotin)
print("Ground Compressor Required Work: ", jetg.compressor.wdotin)
print("Ground Turbine Output Work: ", jetg.turbine.wdotout)
print("Ground Fan Turbine Output Work: ", jetg.fan_turbine.wdotout)
print("Ground Fan Work: ", jetg.bypass_fan.wdotin)

jetg.output()

print('--------------------------Cruise---------------------------------')
print(xc)
print("Specific Thrust Cruise: ", jetc.thrust())
print("TSFC Cruise: ", jetc.tsfc())
print("Exchaust Velocity Cruise: ", jetc.nozzle.uout)

print("Fuel/Air Ratio Cruise (main burner)", xc[1])
print("Fuel/Air Ratio Cruise (afterburner)", xc[2])
print("Max Allowed F/A Cruise (Main): ", jetc.combustor.fmax)
print("Max Allowed F/A Cruise (AB): ", jetc.afterburner.fmax)

print("Cruise Prop Eff: ", jetc.eta_p())
print("Cruise Thermal Eff: ", jetc.eta_th())
print("Cruise Overall Eff: ", jetc.eta_0())

print("Cruise Fuel Pump Required Work: ", jetc.fuel_pump.wdotin)
print("Cruise Compressor Required Work: ", jetc.compressor.wdotin)
print("Cruise Turbine Output Work: ", jetc.turbine.wdotout)
print("Cruise Fan Turbine Output Work: ", jetc.fan_turbine.wdotout)
print("Cruise Fan Work: ", jetc.bypass_fan.wdotin)

jetc.output()