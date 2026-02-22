import numpy as np
import scipy as sp
import sympy as syp
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import os
import pathlib


plt.rcParams.update({'font.size': 18}) 



figSize_torqueFit=[8,8]
scatterFormat_torqueFit={
    'fmt' : 's',
    'color': 'black',
    'markersize': 15,
    'capsize': 3,    
}
fitFormat_torqueFit={
    'color' : 'black',
    'linestyle':'--',
    'linewidth': 3
}


figSize_R1_H=[8,8]
scatterFormat_R1_H={
    'marker':'s',
    'edgecolors':'black',
    'facecolor':'none',
    's':75
}
fitFormat_R1_H={
    'color' : 'red',
    'linewidth': 2,
    'alpha':0.6    
}

figSize_R2_H=[8,8]
scatterFormat_R2_H={
    'marker':'s',
    'edgecolors':'black',
    'facecolor':'none',
    's':75
}
fitFormat_R2_H={
    'color' : 'red',
    'linewidth': 2,
    'alpha':0.6    
}





def symradians(input):
    return syp.pi/180*input

class fitParameter:
    def __init__(self, initialValue, sigma=1, isVariable=True):
        self.isVariable = isVariable
        self.value = initialValue
        self.sigma = sigma
        pass




class effectiveField():
    def __init__(self):
        self.theta, self.phi = syp.symbols("theta, phi")
        self.Btheta = 0
        self.Bphi = 0
        self.labels = []
        self.fieldsValue = {}
        pass

    def externalField(self):
        if f"EXT" in self.labels:
            print("A field with this label is already present. Use another label")
            return
        Bext, thetaB, phiB = syp.symbols(f"B_ext, theta_B_, phi_B_")
        self.Btheta += -Bext*( syp.sin(symradians(self.theta))*syp.sin(symradians(thetaB))*syp.cos(symradians(self.phi-phiB)) + syp.cos(symradians(self.theta))*syp.cos(symradians(thetaB)))
        self.Bphi += Bext*syp.sin(symradians(thetaB))*syp.cos(symradians(self.phi-phiB))
        self.labels.append(f"EXT")

    def demagField(self, B_dem = 0):
        Bdem = syp.symbols("B_dem")
        self.Btheta+=Bdem*syp.cos(symradians(2*self.theta))
        self.Bphi+=0
        self.fieldsValue["B_dem"] = B_dem
        
    def uniaxialField(self, label = ""):
        if f"UNI_{label}" in self.labels:
            print("A field with this label is already present. Use another label")
            return
        Bk, thetak, phik = syp.symbols(f"B_k_{label}, theta_k_{label}, phi_k_{label}")
        self.Btheta += Bk*(1/2*(1-syp.cos(symradians(2*thetak))) * syp.cos(symradians(2*self.theta)) *1/2* (1+syp.cos(symradians(2*(self.phi-phik)))) -syp.sin(symradians(2*thetak))*syp.sin(symradians(2*self.theta))*syp.cos(symradians(self.phi-phik)) - syp.cos(symradians(2*self.theta))*1/2(1+syp.cos(symradians(2*thetak))))
        self.Bphi += -Bk*( syp.cos(symradians(thetak))**2*syp.sin(symradians(self.theta))*syp.cos(symradians(2*(self.phi-phik))) + syp.cos(symradians(self.theta))*syp.cos(symradians(thetak))*syp.sin(symradians(thetak))*syp.cos(symradians((self.phi-phik))))
        self.labels.append(f"UNI_{label}")


class HHmeasurement:
    def __init__(self,sampleName = None):


        self.Bext_var, self.theta_var, self.phi_var = syp.symbols("B_ext, theta, phi")

        self.parameters = {}
        self.finalParameters = {}
        self.sampleName=sampleName
        #self.variables={}
        #self.regressionParameters={}
        #self.staticParameters = {}
        pass

    def finalizeFunction(self, function):
        staticParameters = {key:value.value for key,value in self.parameters.items() if not value.isVariable and key in [s.name for s in function.free_symbols]}
        fittingParameters = {key:value for key,value in self.parameters.items() if value.isVariable and key in [s.name for s in function.free_symbols]}
        substitutedFunction = function.subs(staticParameters)
        print(substitutedFunction)
        lambdaFunction = syp.lambdify([self.variable,*fittingParameters.keys()],substitutedFunction)
        return lambdaFunction, fittingParameters

    def fitFunction(self,function, X, Y, sigma=None, absoluteSigma=False):
        properFunction, fittingParameters = self.finalizeFunction(function)
        p0 = [parameter.value for key, parameter in fittingParameters.items()]
        #sigma = [parameter.sigma for key, parameter in fittingParameters.items()]
        if sigma is None:
            sigma = [1 for i in range(len(X))]
        pars, pcov = curve_fit(properFunction, X, Y, p0, sigma, absolute_sigma=absoluteSigma)
        results = {key: fitParameter(pars[i],np.sqrt(np.diag(pcov)[i]), False) for i,key in enumerate(fittingParameters.keys())} 
        return results
    
    def plotFit(self, function, X, Y, savename=None, savedir = None, ax=None, fitPlotKwargs = None, dataPlotKwargs = None, xlabel = None, ylabel=None, writeLabel=False, numFitPoints = 1e3, xOffset = 0, errorBars=None, vs_one_over_x=False):
        if ax is None:
            fig, ax = plt.subplots()

        X = np.array(X)
        Y = np.array(Y)

        fitFunction, _ = self.finalizeFunction(function)
        parameters = self.getFit_results(function)
        parameters = [par.value for key, par in parameters.items()]

        smooth_x = np.linspace(np.min(X), np.max(X), numFitPoints)
        smooth_y = fitFunction(smooth_x,*parameters)
        smooth_x_values = smooth_x+xOffset
        X = X+xOffset

        

        if vs_one_over_x:
            X = 1/X
            smooth_x_values = 1/smooth_x_values

        if not errorBars:
            ax.scatter(X,Y,**dataPlotKwargs)
        else:
            ax.errorbar(X,Y,errorBars,**dataPlotKwargs)


        ax.plot(smooth_x_values, smooth_y, **fitPlotKwargs)

        if writeLabel:
            ax.legend()
        
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)

        if savedir:
            plt.savefig(os.path.join(savedir+f'{savename}.png'),transparent=True,bbox_inches='tight')


    def getFit_results(self, function):
        for attr_name, attr_value in self.__dict__.items():
            if attr_value is function:
                params = getattr(self, f"{attr_name}_results")
                return params
        raise ValueError("Function not found as an attribute.")
                    

class XYscan(HHmeasurement):
    def __init__(self, field, sampleName=None):
        super().__init__(sampleName=sampleName)
        self.variable = self.phi_var
        self.field = field
        self.R1_L = 0
        self.R2_L = 0
        self.R1_H = 0
        self.R2_H = 0

    def offset(self, R1L0: fitParameter = None, R2L0: fitParameter = None, R1H0: fitParameter = None , R2H0: fitParameter = None):
        R1L_0,R1H_0,R2L_0,R2H_0 = syp.symbols("R_1L0,R_1H0,R_2L0,R_2H0")
        if R1L0 is not None:
            self.R1_L += R1L_0
            self.parameters["R_1L0"]=R1L0
        
        if R2L0 is not None:
            self.R2_L += R2L_0
            self.parameters["R_2L0"]=R2L0
            
        if R1H0:
            self.R1_H += R1H_0
            self.parameters["R_1H0"]=R1H0

        if R2H0:
            self.R2_H += R2H_0
            self.parameters["R_2H0"]=R2H0

    def planarHallEffect(self, R_PHE: fitParameter, phi0: fitParameter):
        """
        Just the normal PHE, going like sin(2phi)
        """
        RPHE, phi_0 = syp.symbols("R_PHE, phi_0")
        self.R1_H += RPHE*syp.sin(symradians(2*(self.phi_var-phi_0)))

        self.parameters["R_PHE"] = R_PHE
        self.parameters["phi_0"] = phi0

    #def ordinaryHallEffect(self, HE: fitParameter, phi0: fitParameter):
    #    
    #    R_HE, phi_0 = syp.symbols("R_HE, phi_0")
    #    self.R1_H += R_HE*self.field*syp.sin(symradians(2*(self.phi_var-phi_0)))
    #    self.parameters["R_HE"] = HE
    #    self.parameters["phi_0"] = phi0

    def OOPmisalign(self, AHE_proj:fitParameter, phiAHE_proj: fitParameter):
        """
        Effect of having a nonzero theta during the measurement.
        This gives you a nonzero mz, so a small effect of the AHE. mz will go like a sin (or cos) of phi for symmetry reasons
        """
        R_AHE_p, phi_0_proj, phi0 = syp.symbols("R_AHE_proj, phi_AHE_proj, phi_0")
        self.R1_H += R_AHE_p*syp.sin(symradians((self.phi_var-phi_0_proj-phi0)))

        self.parameters["R_AHE_proj"] = AHE_proj
        self.parameters[" phi_AHE_proj"] = phiAHE_proj

    def cos3_term(self, R_cos3:fitParameter):
        """
        This is the effect of (mainly) the FieldLikeTorque
        """
        Rcos3 = syp.symbols("R_cos3")
        self.R2_H += Rcos3*syp.cos(symradians(2*(self.phi_var)))*syp.cos(symradians((self.phi_var)))

        self.parameters["R_cos3"] = R_cos3

    def cos_term(self,R_cos:fitParameter):
        """
        This is the effect of the ANE, the SSE, the DL torque, and the ONE
        """
        Rcos = syp.symbols("R_cos")
        self.R2_H += Rcos*syp.cos(symradians((self.phi_var)))

        self.parameters["R_cos"] = R_cos

    def magnetoThermoPower(self, R_MTP:fitParameter):
        """
        This is the effect of the MTP on the y channel, i.e. thermal gradients along y causing a voltage along y
        """


        RMTP = syp.symbols("R_MTP")
        self.R2_H += RMTP*syp.sin(symradians((self.phi_var)))**2

        self.parameters["R_MTP"] = R_MTP

    def planarNernstEffect(self, R_PNE: fitParameter):
        RPNE = syp.symbols("R_PNE")
        self.R2_H += RPNE*syp.sin(symradians(2*(self.phi_var)))

        self.parameters["R_PNE"] = R_PNE




    def fitR1_H(self, alignThreshold = 0.01):
        phi0 = 1
        while np.abs(phi0)>alignThreshold:
            results = self.fitFunction(self.R1_H,self.variable_data, self.R1_H_data) 
            phi0 = results["phi_0"].value
            self.variable_data = self.variable_data-phi0

        self.R1_H_results = results


    def fitR2_H(self):
        self.R2_H_results = self.fitFunction(self.R2_H, self.variable_data, self.R2_H_data)

    
    def plotR1H_fit(self, savedir = None, ax=None, writeLabel= True, numFitPoints=1000):
        if ax is None:
            fig, ax= plt.subplots(figsize = figSize_R1_H)
        
        if savedir is not None: 
            full_savedir = pathlib.Path(savedir) / "R1_H"
            full_savedir.mkdir(parents=True, exist_ok=True)
        else:
            full_savedir = None


        xlabel = r'$\phi_B [^\circ]$' if writeLabel else None
        ylabel = r"$R_\omega^H [\Omega]$" if writeLabel else None
        self.plotFit(self.R1_H, 
                     self.variable_data, 
                     self.R1_H_data,
                     savename=f"{self.sampleName}_R1H_B{int(self.field)*1000}mT_phiScan",
                     savedir=full_savedir,
                     ax=ax,
                     fitPlotKwargs=fitFormat_R1_H,
                     dataPlotKwargs=scatterFormat_R1_H,
                     xlabel=xlabel,
                     ylabel=ylabel,
                     numFitPoints=numFitPoints)

    def plotR2H_fit(self, savedir = None, ax=None, writeLabel= True, numFitPoints=1000):
        if ax is None:
            fig, ax= plt.subplots(figsize = figSize_R1_H)
        
        if savedir is not None:
            full_savedir = pathlib.Path(savedir) / "R2_H"
            full_savedir.mkdir(parents=True, exist_ok=True)
        else:
            full_savedir = None

        xlabel = r'$\phi_B [^\circ]$' if writeLabel else None
        ylabel = r"$R_{2\omega}^H [\Omega]$" if writeLabel else None
        self.plotFit(self.R2_H, 
                     self.variable_data, 
                     self.R2_H_data,
                     savename=f"{self.sampleName}_R2H_B{int(self.field)*1000}mT_phiScan",
                     savedir=full_savedir,
                     ax=ax,
                     fitPlotKwargs=fitFormat_R2_H,
                     dataPlotKwargs=scatterFormat_R2_H,
                     xlabel=xlabel,
                     ylabel=ylabel,
                     numFitPoints=numFitPoints)


class HH_field_fits(HHmeasurement):
    def __init__(self, sampleName=None, XYscans=None, effective_field:effectiveField = None):
        super().__init__(sampleName)
        self.variable = self.Bext_var
        self.XYscans = XYscans
        self.Rcos_function = 0
        self.Rcos3_function = 0

        self.Btheta = effective_field.Btheta.subs({"theta_B_":90, "theta":90, "phi_B_":"phi", **effective_field.fieldsValue})
        self.Bphi = effective_field.Bphi.subs({"theta_B_":90, "theta":90, "phi_B_":"phi", **effective_field.fieldsValue})
        

        self.variable_data = [item.field for item in XYscans]
        self.Rcos_data = [item.R2_H_results["R_cos"] for item in XYscans]
        self.Rcos3_data = [item.R2_H_results["R_cos3"] for item in XYscans]

        self.PHE = np.array([item.R1_H_results["R_PHE"].value for item in XYscans])

    def anomalusNernstEffect(self, ANE: fitParameter):
        RANE = syp.symbols("R_ANE")
        self.Rcos_function+=RANE
        
        self.parameters["R_ANE"] = ANE

    def ordinaryNernstEffect(self, ONE:fitParameter):
        RONE = syp.symbols("R_ONE")
        self.Rcos_function+=RONE*self.Bext_var

        self.parameters["R_ONE"] = ONE

    def dampingLikeTorque(self, AHE, Bdl:fitParameter):
        BDL = syp.symbols("B_dl")
        self.Rcos_function+= 0.5*AHE*BDL/self.Btheta

        self.parameters["B_dl"]=Bdl

    def fieldLikeTorque(self,Bfl: fitParameter):
        PHE, BFL = syp.symbols("R_PHE, B_fl")
        self.Rcos3_function+=-PHE*BFL/self.Bphi

        self.parameters["B_fl"]=Bfl

    
    def fitRcos(self):
        Y = [item.value for item in self.Rcos_data]
        sigma = [item.sigma for item in self.Rcos_data]


        self.Rcos_function_results= self.fitFunction(self.Rcos_function,
                                                      self.variable_data,
                                                      Y,
                                                        sigma, True) 

    def plotRcos_fit(self, savedir = None, ax=None, writeLabel= True, numFitPoints=1000):
        if ax is None:
            fig, ax= plt.subplots(figsize = figSize_torqueFit)
        
        if savedir is not None:
            full_savedir = pathlib.Path(savedir)
            full_savedir.mkdir(parents=True, exist_ok=True)
        else:
            full_savedir = None

        xlabel = r'$1/B_\theta [T^{-1}]$' if writeLabel else None
        ylabel = r"$R_{cos}] [\Omega]$" if writeLabel else None
        self.plotFit(self.Rcos_function, 
                     #[-1/self.Btheta.subs("B_ext",B) for B in self.variable_data], 
                     self.variable_data,
                     [item.value for item in self.Rcos_data],
                     savename=f"{self.sampleName}_Rcos_vs_oneOverB",
                     savedir=full_savedir,
                     ax=ax,
                     fitPlotKwargs=fitFormat_torqueFit,
                     dataPlotKwargs=scatterFormat_torqueFit,
                     xlabel=xlabel,
                     ylabel=ylabel,
                     numFitPoints=numFitPoints,
                     xOffset=-self.Btheta.subs("B_ext",0),
                     errorBars=[item.sigma for item in self.Rcos_data],
                     vs_one_over_x=True
                     )
        
    def fit_Rcos3(self):
        Y =     np.array([item.value for item in self.Rcos3_data])
        sigma = np.array([item.sigma for item in self.Rcos3_data])

        rescaledY = Y/self.PHE
        rescaledSigma = sigma/self.PHE


        self.Rcos3_function=self.Rcos3_function.subs("R_PHE",1)

        self.Rcos3_function_results = self.fitFunction(self.Rcos3_function,
                                                       self.variable_data,
                                                       rescaledY,
                                                       rescaledSigma,
                                                       absoluteSigma=True)
        
    def plotRcos3_fit(self, savedir = None, ax=None, writeLabel= True, numFitPoints=1000):
        if ax is None:
            fig, ax= plt.subplots(figsize = figSize_torqueFit)
        
        if savedir is not None:
            full_savedir = pathlib.Path(savedir)
            full_savedir.mkdir(parents=True, exist_ok=True)
        else:
            full_savedir = None

        xlabel = r'$1/B_\phi [T^{-1}]$' if writeLabel else None
        ylabel = r"$R_{cos3}] [\Omega]$" if writeLabel else None
        self.plotFit(self.Rcos3_function, 
                     #[-1/self.Btheta.subs("B_ext",B) for B in self.variable_data], 
                     self.variable_data*self.PHE,
                     [item.value for item in self.Rcos3_data],
                     savename=f"{self.sampleName}_Rcos_vs_oneOverB",
                     savedir=full_savedir,
                     ax=ax,
                     fitPlotKwargs=fitFormat_torqueFit,
                     dataPlotKwargs=scatterFormat_torqueFit,
                     xlabel=xlabel,
                     ylabel=ylabel,
                     numFitPoints=numFitPoints,
                     xOffset=-self.Bphi.subs("B_ext",0),
                     errorBars=[item.sigma for item in self.Rcos3_data],
                     vs_one_over_x=True
                     )