#%% Import packages
import openseespy.opensees as ops
import opsvis as opsv
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from os import listdir
from os.path import isfile, join
import pygad
from sklearn.metrics import mean_squared_error
import csv

#%% Create inputs
def Create_inputs():
    #%% Inputs
    CLTpanel = "yes"
    beamOnly= "no"  
    truss_el = "no"                      
    Dmax =  50.0
    Dincr = 0.5
  
    # FRAME geom properties
    L = 5000                   # frame lenght  
    H = 3100                   # frame height
    Bc, Hc = 300,300           # columns dimensions 
    BbFactor, HbFactor = 1, 10          # beams  dimensions
    c = 30                     # concrete cover   
    
    # PANEL geom properties
    CLT_thick = 60             # timber panel thickness 
    n_screw_col, n_screw_beam = 20, 10      #number of screw
    gap= 20.0                  # gap between the panel and the frame structure 
 
    #LOADS
    ni= 0.05                   # column stress
    EleLoad = 25.0             # beam uniformly distributed load N/mm 

    # MATERIAL and ELEMENT properties
    Sections = "Fiber"                         #Put fiber to use "Fiber" sections, "Elastic" to use elastic sections
    Beam_Column_elements ='dispBeamColumn'     # forceBeamColumn, dispBeamColumn, nonlinearBeamColumn
    geomTransf = 'PDelta'                      # Linear, PDelta, Corotational 
    IntegrationType = 'Lobatto'                #Lobatto, Legendre, NewtonCotes, Radau, Trapezoidal, CompositeSimpson, UserDefined, FixedLocation, LowOrder, MidDistance
    Connection = "zeroLength"
    # material ID
    IDconf = 1 			        # material ID tag -- confined cover concrete (here used for complete section)
    IDconcU = 2 			    # material ID tag -- unconfined cover concrete (here used for complete section)
    IDreinf = 3 				# material ID tag -- reinforcement            
    IDlink = 5                  # material ID tag -- screw
    IDtimber = 6                # material ID tag -- timber
    IDtruss = 7                 # material ID tag -- truss
    IDdowel1 = 8
    IDdowel3 = 9
    
    mat1, mat2= IDdowel1, IDdowel3
    #mat1, mat2= IDlink, IDlink
    
    # CONCRETE properties
    fc = -16.73           	    # CONCRETE Compressive Strength (+Tension, -Compression)
    # STEEL properties
    Fy = 440			    # STEEL yield stress
    Es = 210000.0			# modulus of steel
    Bs = 0.02				# strain-hardening ratio 
    #REBAR
    #columns rebar
    numBarsColtop, numBarsColside, numBarsColbot= 1,1,1 
    rho_col= 0.017               # reinforcement ratio col  
    #beams rebar
    numBarsBeamtop, numBarsBeambot = 1, 1               # number of longitudinal-reinforcement bars in column. (symmetric top & bot)
    rho_beamtop= 0.0085              # reinforcement ratio beam
    rho_beambotFactor= 0.75              # reinforcement ratio beam
  
    #number of fibers 
    nFibZ = 1
    nFib = 20
    nFibCover, nFibCore = 2, 16 

    #timber panel properties
    Ex = 11000
    Ey = 370
    Ez = 370
    vxy = 0.042
    vyz = 0.027
    vzx = 0.602
    Gxy = 690
    Gyz = 690
    Gzx = 69
    
    #screw properties
    strain = (-60.0, -30.0, -4.4, 0.0, 4.4, 30.0, 60.0)
    stress = (-7.9*1000, -10.5*1000, -5.3*1000, 0.0, 5.3*1000, 10.5*1000, 7.9*1000)

    matArg_dowel1 = (49., 60.2, 3.5, 0.6, 1.06, 1, 0.03, 1.3, 0.5, 0.33, 0.46)
    matArg_dowel3 = (117., 37.2, 10.3, 1, 1.06, 1.01, 0.25, 1.2, 0.97, 0.15, 0.2)      
    piecePar = (8.4, 4180., 10.8, 5350., 20.8, 3400., 36.04, 0.0)#, -0.1, -230., -2.3, -490., -8.4, -4180., -10.8, -5350., -20.8, -3400., -36.04, 0.0) 
    bezierpar = (0.3, 560., 4.2, 3220., 11., 3901., 40.)
    

    plt.rcParams['font.family']= ['Times New Roman']
    plt.rcParams.update({'font.size':12})
    
    CLT=locals()    
    
    return CLT

class Frame_OS:
    def __init__(self,CLT):
        self.CLT=CLT
        self.plot_sections=True
        self.CLT=self.update_model()

    def update_model(self): 
       
        globals().update(self.CLT) 
        
        # GEOMETRY
        
        Bb = Bc*BbFactor 
        Hb = L/HbFactor
        rho_beambot = rho_beamtop*rho_beambotFactor        
        
        # REBARS section
        barAreaCol = (Bc*Hc*rho_col)/4                                              # area of longitudinal-reinforcement bars
        barAreaBeamTop = (Bb*Hb*rho_beamtop)           # area of longitudinal-reinforcement bars
        barAreaBeamBot = (Bb*Hb*rho_beambot)           # area of longitudinal-reinforcement bars

        # RIGID link
        y1col, z1col , y2col= Hc/2.0, Bc/2.0, 0.5*(Hc-2*c)/3.0
        y1beam, z1beam, y2beam= Hb/2.0, Bb/2.0, 0.5*(Hb-2*c)/3.0
        rigidLength_col = y1col+gap 
        rigidLength_beam = y1beam+gap 
        
        # LOADS
        NodalLoad = (ni*(Bc*Hc*fc))      

        # CONCRETE properties         
        Ec = 22000*((-fc/10)**0.3)  # Concrete Elastic Modulus (the term in sqr root needs to be in MPa

        # unconfined concrete
        fc1U = fc			        # UNCONFINED concrete (todeschini parabolic model), maximum stress
        eps1U = -0.002			    # strain at maximum strength of unconfined concrete
        fc2U =  0.2*fc1U		    # ultimate stress
        eps2U = -0.0035		     	# strain at ultimate stress
        Lambda = 0.1				# ratio between unloading slope at $eps2 and initial slope $Ec

        # tensile-strength properties
        ftU = 0.3*((-fc1U)**(2/3))		# tensile strength +tension
        Ets = ftU/0.002			        # tension softening stiffness

        # nominal concrete compressive strength
        fcc = fc            	    # CONCRETE Compressive Strength (+Tension, -Compression)
        Ecc = 22000*((-fcc/10)**0.3)  # Concrete Elastic Modulus (the term in sqr root needs to be in MPa

        # confined concrete
        fcc1U = fcc			        # UNCONFINED concrete (todeschini parabolic model), maximum stress
        epsc1U = -0.002			    # strain at maximum strength of unconfined concrete
        fcc2U =  0.2*fc1U		    # ultimate stress
        epsc2U = -0.0035		    # strain at ultimate stress
        Lambda = 0.1				# ratio between unloading slope at $eps2 and initial slope $Ec

        # tensile-strength properties
        ftcU = 0.3*((-fc1U)**(2/3))		# tensile strength +tension
        Etsc = ftU/0.002			        # tension softening stiffness    

        #%% Create the grid
        
        # Create x and z mesh                 
        x = np.concatenate((np.array([0]),np.linspace(rigidLength_beam, L-rigidLength_beam, n_screw_beam+1)))#
        x = np.concatenate((x,np.array([L])))  
        z = np.concatenate((np.array([0]),np.linspace(rigidLength_col, H-rigidLength_col, n_screw_col+1)))#
        z = np.concatenate((z,np.array([H])))    
        xv, zv = np.meshgrid(x, z)
        # Create dic containing frame elements   
        Col1={'x':xv[:,0], 'z':zv[:,0], 'tag':10000+np.linspace(0,len(xv[:,0])-1,len(xv[:,0]))}
        Col2={'x':xv[:,-1], 'z':zv[:,0], 'tag':20000+np.linspace(0,len(xv[:,0])-1,len(xv[:,0]))}
        Beam1={'x':xv[-1,:], 'z':zv[-1,:], 'tag':30000+np.linspace(0,len(xv[0,:])-1,len(xv[0,:]))}
        Beam2={'x':xv[-1,:], 'z':zv[0,:], 'tag':40000+np.linspace(0,len(xv[0,:])-1,len(xv[0,:]))}  
        # Create dic containing rigid link elements   
        Rigid_Col1={'x':xv[1:((Col1['x'].shape[0])-1),1], 'z':zv[1:((Col1['x'].shape[0])-1),0], 'tag':50001+np.linspace(0,len(xv[:,0])-3,len(xv[:,0])-2)}
        Rigid_Col2={'x':xv[1:((Col1['x'].shape[0])-1),-2], 'z':zv[1:((Col1['x'].shape[0])-1),0], 'tag':60001+np.linspace(0,len(xv[:,0])-3,len(xv[:,0])-2)}
        Rigid_Beam1={'x':xv[-2,1:((Beam1['x'].shape[0])-1)], 'z':zv[-2,1:((Beam1['z'].shape[0])-1)], 'tag':70001+np.linspace(0,len(xv[0,:])-3,len(xv[0,:])-2)}
        Rigid_Beam2={'x':xv[-2,1:((Beam2['x'].shape[0])-1)], 'z':zv[1,1:((Beam2['z'].shape[0])-1)], 'tag':80001+np.linspace(0,len(xv[0,:])-3,len(xv[0,:])-2)} 
        # Create dic containing zero-lenght elements  
        Link1={'i': 50001+np.linspace(0,len(xv[:,0])-3,len(xv[:,0])-2), 'j': (np.linspace(1,int(Rigid_Col1['x'].shape[0]),(int(Rigid_Col2['x'].shape[0])))*int(Rigid_Beam1['x'].shape[0]))-int(Rigid_Beam1['x'].shape[0])+1, 'tag':100001+np.linspace(0,len(xv[:,0])-3,len(xv[:,0])-2)}
        Link2={'i': 60001+np.linspace(0,len(xv[:,0])-3,len(xv[:,0])-2), 'j': (np.linspace(1,int(Rigid_Col2['x'].shape[0]),int(Rigid_Col2['x'].shape[0])))*int(Rigid_Beam1['x'].shape[0]), 'tag':200001+np.linspace(0,len(xv[:,0])-3,len(xv[:,0])-2)}
        Link3={'i': 70001+np.linspace(0,len(xv[0,:])-3,len(xv[0,:])-2), 'j': (np.linspace((n_screw_col*(n_screw_beam+1)+1),(n_screw_col+1)*(n_screw_beam+1),n_screw_beam+1)), 'tag':300001+np.linspace(0,len(xv[0,:])-3,len(xv[0,:])-2)}
        Link4={'i': 80001+np.linspace(0,len(xv[0,:])-3,len(xv[0,:])-2), 'j': (np.linspace(1,(n_screw_beam+1),n_screw_beam+1)), 'tag':400001+np.linspace(0,len(xv[0,:])-3,len(xv[0,:])-2)}
        # Create dic containing shell elements               
        Shell={'x':xv[1,1:(n_screw_beam+2)], 'z':zv[1:(n_screw_col+2),1], 'tag':np.linspace(1,(n_screw_col)*(n_screw_beam),(n_screw_col)*(n_screw_beam))}
        
        CLT=locals()     
        return CLT
    
    def clean_OS_model(self):
        ops.wipe()
          
    #def create_model(self,input_mat=(1000, 1000, 0.1, 2)):    
    def create_model(self, input_mat= (1000)):    
             
        globals().update(self.CLT) 
        
        #%% Create ModelBuilder (with two-dimensions and 3 DOF/node)
        ops.model('basic', '-ndm', 3, '-ndf', 6)

        #%% Create Nodes
        def create_nodes_col(dic):
            for i in range(Col1['x'].shape[0]):
                ops.node(int(dic['tag'][i]), dic['x'][i], 0, dic['z'][i])

        def create_nodes_beam(dic):
            for i in range(Beam1['x'].shape[0]):
                ops.node(int(dic['tag'][i]), dic['x'][i], 0, dic['z'][i])

        def create_nodes_rigidLength_col(dic):
            for i in range(1,Rigid_Col1['x'].shape[0]-1):
                ops.node(int(dic['tag'][i]), dic['x'][i], 0, dic['z'][i])
             
        def create_nodes_rigidLength_beam(dic):
            for i in range(1,Rigid_Beam1['x'].shape[0]-1):
                ops.node(int(dic['tag'][i]), dic['x'][i], 0, dic['z'][i])
               
        def create_nodes_shell(Shell):
            for j in range(0,Shell['z'].shape[0]):
                for i in range(0,Shell['x'].shape[0]):
                    ops.node(int(j*(n_screw_beam+1)+i+1),Shell['x'][i], 0, Shell['z'][j])

        def base_fix(base):
            ops.fix(int(base['tag'][0]),1,1,1,1,1,1)

        # Create columns and beams nodes                                            
        create_nodes_col(Col1)
        create_nodes_col(Col2)
        create_nodes_beam(Beam1)
        create_nodes_beam(Beam2)
        # Fix column base nodes      
        base_fix(Col1)
        base_fix(Col2)             
        # Connect columns to beams 
        ops.rigidLink ('beam', int(Col1['tag'][-1]), int(Beam1['tag'][0]))
        ops.rigidLink ('beam', int(Col2['tag'][-1]), int(Beam1['tag'][-1]))
        ops.rigidLink ('beam', int(Col1['tag'][0]), int(Beam2['tag'][0]))
        ops.rigidLink ('beam', int(Col2['tag'][0]), int(Beam2['tag'][-1]))
 
        #%% Create Materials 
       
        ops.uniaxialMaterial('Concrete02', IDconcU, fc1U, eps1U, fc2U, eps2U, Lambda, ftU, Ets) # build cover concrete (unconfined)
        ops.uniaxialMaterial('Concrete02', IDconf, fcc1U, epsc1U, fcc2U, epsc2U, Lambda, ftcU, Etsc) # build cover concrete (confined)
        ops.uniaxialMaterial('Steel01', IDreinf, Fy, Es, Bs) # build reinforcement material
        ops.uniaxialMaterial('ElasticMultiLinear', IDlink, 0.0, '-strain', *strain, '-stress', *stress)
        ops.nDMaterial('ElasticOrthotropic', IDtimber, Ex, Ey, Ez, vxy, vyz, vzx, Gxy, Gyz, Gzx) 
        ops.uniaxialMaterial ('DowelType', IDdowel1, *matArg_dowel1 , '-piecewise', *piecePar)
        ops.uniaxialMaterial ('DowelType', IDdowel3,  *matArg_dowel3, '-bezier', *bezierpar)
       
        #%% Create Sections
        SecTag_col= 1          # Columns tag
        SecTag_beam= 2         # Beams tag
        geomTransf_col= 1      # Columns transformation tag
        geomTransf_beam= 2     # Beams transformation tag
        np_intcol = 3        # Number of integration points along length of element
        np_intbeam= 3        # Number of integration points along length of element

        ops.geomTransf(geomTransf, geomTransf_col,  0., 1., 0.)   # columns
        ops.geomTransf(geomTransf, geomTransf_beam, 0., 1., 0.)   # beams
          
        if Sections=="Elastic": 
            # Columns
            ops.section('Elastic', SecTag_col, Ec,Bc*Hc,(1/12)*Hc*Bc**3, (1/12)*Bc*Hc**3,18000 ,0.141*Hc*Bc**3)
            # Beams
            ops.section('Elastic', SecTag_beam, Ec, (1/12)*Bb*Hb**3,18000, Bb*Hb,(1/12)*Hb*Bb**3, 0.196*Hb*Bb**3)

        else: 
            # Columns
            fiber_col= [['section', 'Fiber',  SecTag_col, '-GJ', 1.0e6],
                     ['patch', 'rect', IDconf, nFibCore, nFibZ, c-y1col, c-z1col, y1col-c, z1col-c],
                     ['patch', 'rect', IDconcU, nFib, nFibZ, -y1col, -z1col, y1col, c-z1col],
                     ['patch', 'rect', IDconcU, nFib, nFibZ, -y1col, z1col-c, y1col, z1col],
                     ['patch', 'rect', IDconcU, nFibCover, nFibZ, -y1col, c-z1col, c-y1col, z1col-c],
                     ['patch', 'rect', IDconcU, nFibCover, nFibZ, y1col-c, c-z1col, y1col, z1col-c],
                     ['layer', 'straight', IDreinf, numBarsColtop, barAreaCol, y1col-c, 0., y1col-c, 0.],
                     ['layer', 'straight', IDreinf, numBarsColside, barAreaCol, y1col-(y1col/numBarsColside), z1col-c, -y1col+(y1col/numBarsColside), z1col-c],
                     ['layer', 'straight', IDreinf, numBarsColside, barAreaCol, y1col-(y1col/numBarsColside), c-z1col, -y1col+(y1col/numBarsColside), c-z1col],
                     ['layer', 'straight', IDreinf, numBarsColtop, barAreaCol, c-y1col, 0., c-y1col, 0.]]
            # Beams
            fiber_beam = [['section', 'Fiber',  SecTag_beam, '-GJ', 1.0e6],
                     ['patch', 'rect', IDconf, nFibCore, nFibZ, c-y1beam, c-z1beam, y1beam-c, z1beam-c],
                     ['patch', 'rect', IDconcU, nFib, nFibZ, -y1beam, -z1beam, y1beam, c-z1beam],
                     ['patch', 'rect', IDconcU, nFib, nFibZ, -y1beam, z1beam-c, y1beam, z1beam],
                     ['patch', 'rect', IDconcU, nFibCover, nFibZ, -y1beam, c-z1beam, c-y1beam, z1beam-c],
                     ['patch', 'rect', IDconcU, nFibCover, nFibZ, y1beam-c, c-z1beam, y1beam, z1beam-c],
                     ['layer', 'straight', IDreinf, numBarsBeamtop, barAreaBeamTop, y1beam-c, 0., y1beam-c, 0.],
                     ['layer', 'straight', IDreinf, numBarsBeambot, barAreaBeamBot, c-y1beam, 0., c-y1beam, 0.]]            
           
            self.fiber_col=fiber_col
            self.fiber_beam=fiber_beam
            
            opsv.fib_sec_list_to_cmds(fiber_col)
            opsv.fib_sec_list_to_cmds(fiber_beam)            
        
        #%% Create Elements     
        
        Int_col= 1           # Column integration tag 
        Int_beam= 2          # Beam integration tag 
        # integration
        ops.beamIntegration(IntegrationType, Int_col, SecTag_col, np_intcol)
        ops.beamIntegration(IntegrationType, Int_beam, SecTag_beam, np_intbeam)
             
        # Create columns elements:
        for i in range(Col1['tag'].shape[0]-1):
            ops.element(Beam_Column_elements, int(Col1['tag'][i]), int(Col1['tag'][i]), int(Col1['tag'][i+1]), geomTransf_col, Int_col)
            ops.element(Beam_Column_elements, int(Col2['tag'][i]), int(Col2['tag'][i]), int(Col2['tag'][i+1]), geomTransf_col, Int_col)

        # Create beam elements:    
        for i in range(Beam1['tag'].shape[0]-1):
            ops.element(Beam_Column_elements, int(Beam1['tag'][i]), int(Beam1['tag'][i]), int(Beam1['tag'][i+1]), geomTransf_beam, Int_beam)
            ops.element(Beam_Column_elements, int(Beam2['tag'][i]), int(Beam2['tag'][i]), int(Beam2['tag'][i+1]), geomTransf_beam, Int_beam)
          
        #Create shell elements and metal connections:
        if CLTpanel== "yes": 
            if beamOnly== "yes": 
                # create shell nodes: 
                create_nodes_shell(Shell)
                # define shell sections:        
                ops.section('PlateFiber', 3, IDtimber, CLT_thick)    
                # define shell elements:   
                for j in range (0,Rigid_Col1['x'].shape[0]-1):
                    for i in range(1,Rigid_Beam1['x'].shape[0]):
                        ops.element ('ShellMITC4', i+(j*n_screw_beam), (j*(n_screw_beam+1))+i, (j*(n_screw_beam+1))+i+n_screw_beam+1, (j*(n_screw_beam+1))+i+n_screw_beam+2,(j*(n_screw_beam+1))+i+1, 3)
                
                # create rigidLink nodes:
                create_nodes_rigidLength_beam(Rigid_Beam1) 
                create_nodes_rigidLength_beam(Rigid_Beam2) 
                # create rigidLink elements:                          
                for i in range(1,Rigid_Beam1['x'].shape[0]-1):  
                    rigid_link3=('beam', int(Beam1['tag'][i+1]), int(Link3['i'][i]))
                    rigid_link4=('beam', int(Beam2['tag'][i+1]), int(Link4['i'][i]))
                    ops.rigidLink (*rigid_link3)
                    ops.rigidLink (*rigid_link4)                  
                # create zero-length elements:
                for i in range (1, Rigid_Beam1['x'].shape[0]-1):
                    if Connection == "zeroLength": 
                        Element_3=('zeroLength', int(Link3['tag'][i]), int(Link3['i'][i]), int(Link3['j'][i]), '-mat', mat1, mat2, '-dir', 1, 3)
                        Element_4=('zeroLength', int(Link4['tag'][i]), int(Link4['i'][i]), int(Link4['j'][i]), '-mat', mat1, mat2, '-dir', 1, 3)   
                    else:      
                        Element_3= ('CoupledZeroLength', int(Link3['tag'][i]), int(Link3['i'][i]), int(Link3['j'][i]), 1, 3, mat1, mat2)
                        Element_4= ('CoupledZeroLength', int(Link4['tag'][i]), int(Link4['i'][i]), int(Link4['j'][i]), 1, 3, mat1, mat2,)
                     
                    ops.element(*Element_3)
                    ops.element(*Element_4)        
                     
            else:                             
                # create shell nodes:
                create_nodes_shell(Shell)
                # define shell section:                 
                ops.section('PlateFiber', 3, IDtimber, int(CLT_thick))    # define shell elements: 
                # create shell elements:        
                for j in range (0,Rigid_Col1['x'].shape[0]-1):
                    for i in range(1,Rigid_Beam1['x'].shape[0]):
                        ops.element ('ShellMITC4', int(i+(j*n_screw_beam)), int((j*(n_screw_beam+1))+i), int((j*(n_screw_beam+1))+i+n_screw_beam+1), int((j*(n_screw_beam+1))+i+n_screw_beam+2),int((j*(n_screw_beam+1))+i+1), 3)
 
                # create rigidLink nodes:
                create_nodes_rigidLength_col(Rigid_Col1)
                create_nodes_rigidLength_col(Rigid_Col2)
                create_nodes_rigidLength_beam(Rigid_Beam1) 
                create_nodes_rigidLength_beam(Rigid_Beam2) 
                for i in range(1,Rigid_Col1['x'].shape[0]-1):
                    rigid_link1=('beam', int(Col1['tag'][i+1]), int(Link1['i'][i]))
                    rigid_link2=('beam', int(Col2['tag'][i+1]), int(Link2['i'][i]))
                    ops.rigidLink (*rigid_link1)
                    ops.rigidLink (*rigid_link2)                              
                for i in range(1,Rigid_Beam1['x'].shape[0]-1):  
                    rigid_link3=('beam', int(Beam1['tag'][i+1]), int(Link3['i'][i]))
                    rigid_link4=('beam', int(Beam2['tag'][i+1]), int(Link4['i'][i]))
                    ops.rigidLink (*rigid_link3)
                    ops.rigidLink (*rigid_link4)
                # create zero-length elements:
                for i in range (1, Rigid_Col1['x'].shape[0]-1):
                    if Connection == "zeroLength":
                        Element_1=('zeroLength', int(Link1['tag'][i]), int(Link1['i'][i]), int(Link1['j'][i]), '-mat', mat1, mat2, '-dir', 1, 3)
                        Element_2=('zeroLength', int(Link2['tag'][i]), int(Link2['i'][i]), int(Link2['j'][i]), '-mat', mat1, mat2, '-dir', 1, 3)      
                    else:
                        Element_1= ('CoupledZeroLength', int(Link1['tag'][i]), int(Link1['i'][i]), int(Link1['j'][i]), 1, 3, mat1, mat2)
                        Element_2= ('CoupledZeroLength', int(Link2['tag'][i]), int(Link2['i'][i]), int(Link2['j'][i]), 1, 3, mat1, mat2)
   
                    ops.element(*Element_1)
                    ops.element(*Element_2)
                for i in range (1, Rigid_Beam1['x'].shape[0]-1):
                    if Connection == "zeroLength":
                        Element_3=('zeroLength', int(Link3['tag'][i]), int(Link3['i'][i]), int(Link3['j'][i]), '-mat', mat1, mat2, '-dir', 1, 3)
                        Element_4=('zeroLength', int(Link4['tag'][i]), int(Link4['i'][i]), int(Link4['j'][i]), '-mat', mat1, mat2, '-dir', 1, 3)      
                    else: 
                        Element_3= ('CoupledZeroLength', int(Link3['tag'][i]), int(Link3['i'][i]), int(Link3['j'][i]), 1, 3, mat1, mat2)
                        Element_4= ('CoupledZeroLength', int(Link4['tag'][i]), int(Link4['i'][i]), int(Link4['j'][i]), 1, 3, mat1, mat2)
            
                    ops.element(*Element_3)
                    ops.element(*Element_4)

        # Create the equivalent truss elements
        if truss_el=="yes":
            if truss_mat=="dowel":
                K = input_mat [0] 
                fy1 = input_mat[1]
                K2 = input_mat[2]
                fmax = input_mat[3]
                K3 = input_mat[4]
                fres = input_mat[5]
                K4 = input_mat[6]
        
        
                uy = fy1/K               
                umax = uy+((fmax-fy1)/(K*K2))                         
                ures= umax+((fres-fmax)/(K*K3))   
                fu= 0
                uu= ures+(-fres/(K*K4))                
                pts = [uy,fy1,umax,fmax,ures,fres,uu,fu]
        
                ops.uniaxialMaterial('DowelType', IDtruss, *matArg_dowel1 , '-piecewise', *pts)
            else:            
         
                K = input_mat [0] 
                fy = input_mat[1]
                alpha = input_mat[2]
                #fres = input_mat[3]
                #mu = input_mat[4]
                
                uy = fy/K      
                fmax = 0 
                umax = uy+((-fy)/(K*alpha))                          
                fu= 0
                uu= umax*10              
                pts = [uy, fy, umax, fmax,uu, fu]#, ures, fres, uu, fu]
        
                ops.uniaxialMaterial('DowelType', IDtruss, *matArg_dowel1 , '-piecewise', *pts)                             
                
                
                
            #ops.uniaxialMaterial('Elastic', IDtruss, *input_mat)
            #ops.uniaxialMaterial('MultiLinear', IDtruss,*pts)
            ops.element('Truss', 9999, int(Col1['tag'][0]),int(Col2['tag'][-1]), 1, IDtruss) 
            ops.element('Truss', 9998, int(Col2['tag'][0]),int(Col1['tag'][-1]), 1, IDtruss) 

    #%% Define+Perform the gravity analysis
 
    
    def gravity_analysis(self):
        
        globals().update(self.CLT)
        
        ops.timeSeries('Linear', 1)
        ops.pattern('Plain', 1, 1)
        # apply load at the top of the columns
        ops.load(int(Col1['tag'][-1]), 0.0, 0.0, NodalLoad, 0., 0., 0.)
        ops.load(int(Col2['tag'][-1]), 0.0, 0.0, NodalLoad, 0., 0., 0.)
        #print (NodalLoad)
        # apply uniform distributed load along the beam  
        for i in range (int(Beam1['tag'].shape[0])-1):
            ops.eleLoad('-ele',int(Beam1['tag'][i]),'-type', '-beamUniform', EleLoad, 0.,0. )
        #print (EleLoad)    
        # define the analysis
        ops.system('BandGeneral')
        ops.constraints('Lagrange')
        ops.numberer('Plain')
        ops.test('EnergyIncr', 1.0e-5, 200)
        ops.algorithm('Newton')
        ops.integrator('LoadControl', 1/100)
        ops.analysis('Static')
        
        ops.analyze(100)
          
#%% Define+Perform the pushover analysis
    
    # def push_analysis(self, case_an=0):
    #     import numpy as np
    #     import openseespy.opensees as ops
    
    #     globals().update(self.CLT)
    
    #     ops.loadConst('-time', 0.0)
    #     maxNumIter = 1000
    #     tol = 2.5
    
    #     ops.timeSeries('Linear', 2)
    #     ops.pattern('Plain', 2, 2)
    #     ops.load(int(Col1['tag'][-1]), 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    #     ops.load(int(Col2['tag'][-1]), 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    
    #     ops.wipeAnalysis()
    #     ops.constraints('Transformation')
    #     ops.numberer('RCM')
    #     ops.system('BandGen')
    #     ops.test('EnergyIncr', tol, maxNumIter)
    #     ops.algorithm('KrylovNewton')
    #     ops.integrator('DisplacementControl', int(Col2['tag'][-1]), 1, Dincr)
    #     ops.analysis('Static')
    
    #     Nsteps = int(Dmax / Dincr)
    #     data = np.zeros((Nsteps + 1, 2))
    
    #     Col_sx_F1 = np.zeros((Nsteps + 1, len(Col1['tag']) - 1))
    #     Col_dx_F1 = np.zeros((Nsteps + 1, len(Col2['tag']) - 1))
    #     Beam_top_F1 = np.zeros((Nsteps + 1, len(Beam1['tag']) - 1))
    #     Beam_bot_F1 = np.zeros((Nsteps + 1, len(Beam2['tag']) - 1))
    
    #     Col_sx_F2 = np.zeros_like(Col_sx_F1)
    #     Col_dx_F2 = np.zeros_like(Col_dx_F1)
    #     Beam_top_F2 = np.zeros_like(Beam_top_F1)
    #     Beam_bot_F2 = np.zeros_like(Beam_bot_F1)
    
    #     Col_sx_F3 = np.zeros_like(Col_sx_F1)
    #     Col_dx_F3 = np.zeros_like(Col_dx_F1)
    #     Beam_top_F3 = np.zeros_like(Beam_top_F1)
    #     Beam_bot_F3 = np.zeros_like(Beam_bot_F1)
    
    #     Col_sx_F4 = np.zeros_like(Col_sx_F1)
    #     Col_dx_F4 = np.zeros_like(Col_dx_F1)
    #     Beam_top_F4 = np.zeros_like(Beam_top_F1)
    #     Beam_bot_F4 = np.zeros_like(Beam_bot_F1)
    
    #     Col_sx_F5 = np.zeros_like(Col_sx_F1)
    #     Col_dx_F5 = np.zeros_like(Col_dx_F1)
    #     Beam_top_F5 = np.zeros_like(Beam_top_F1)
    #     Beam_bot_F5 = np.zeros_like(Beam_bot_F1)
    
    #     Col_sx_F6 = np.zeros_like(Col_sx_F1)
    #     Col_dx_F6 = np.zeros_like(Col_dx_F1)
    #     Beam_top_F6 = np.zeros_like(Beam_top_F1)
    #     Beam_bot_F6 = np.zeros_like(Beam_bot_F1)
    
    #     for j in range(Nsteps):
    #         ok = ops.analyze(1)
    #         if ok == 0:
    #             data[j + 1, 0] = ops.nodeDisp(int(Col2['tag'][-1]), 1)
    #             data[j + 1, 1] = ops.getLoadFactor(2)
    #         else:
    #             retry = 0
    #             Dincr_tmp = Dincr / 2
    #             converged = False
    
    #             while retry < 5 and not converged:
    #                 ops.test('NormDispIncr', tol, maxNumIter)
    #                 ops.algorithm('Newton')
    #                 ops.integrator('DisplacementControl', int(Col2['tag'][-1]), 1, Dincr_tmp)
    #                 ok = ops.analyze(1)
    #                 if ok == 0:
    #                     converged = True
    #                     data[j + 1, 0] = ops.nodeDisp(int(Col2['tag'][-1]), 1)
    #                     data[j + 1, 1] = ops.getLoadFactor(2)
    #                     ops.test('EnergyIncr', tol, maxNumIter)
    #                     ops.algorithm('KrylovNewton')
    #                     ops.integrator('DisplacementControl', int(Col2['tag'][-1]), 1, Dincr)
    #                 else:
    #                     Dincr_tmp /= 2
    #                     retry += 1
    
    #             if not converged:
    #                 print(f'Warning: step {j} not converged after retries.')
    #                 break
    
    #         progress_bar(j, Nsteps - 1, prefix='Solution_case n.' + str(case_an) + ':')
    
    #         for i in range(len(Col1['tag']) - 1):
    #             for dof in range(6):
    #                 exec(f"Col_sx_F{dof+1}[j+1,i] = ops.eleForce(int(Col1['tag'][i]), {dof+1})")
    #                 exec(f"Col_dx_F{dof+1}[j+1,i] = ops.eleForce(int(Col2['tag'][i]), {dof+1})")
    
    #         for i in range(len(Beam1['tag']) - 1):
    #             for dof in range(6):
    #                 exec(f"Beam_top_F{dof+1}[j+1,i] = ops.eleForce(int(Beam1['tag'][i]), {dof+1})")
    #                 exec(f"Beam_bot_F{dof+1}[j+1,i] = ops.eleForce(int(Beam2['tag'][i]), {dof+1})")
    
    #     Push_results = {'ForceDisp': data}
    
    #     F1 = {'Col_sx_F1': Col_sx_F1, 'Col_dx_F1': Col_dx_F1, 'Beam_top_F1': Beam_top_F1, 'Beam_bot_F1': Beam_bot_F1}
    #     F2 = {'Col_sx_F2': Col_sx_F2, 'Col_dx_F2': Col_dx_F2, 'Beam_top_F2': Beam_top_F2, 'Beam_bot_F2': Beam_bot_F2}
    #     F3 = {'Col_sx_F3': Col_sx_F3, 'Col_dx_F3': Col_dx_F3, 'Beam_top_F3': Beam_top_F3, 'Beam_bot_F3': Beam_bot_F3}
    #     F4 = {'Col_sx_F4': Col_sx_F4, 'Col_dx_F4': Col_dx_F4, 'Beam_top_F4': Beam_top_F4, 'Beam_bot_F4': Beam_bot_F4}
    #     F5 = {'Col_sx_F5': Col_sx_F5, 'Col_dx_F5': Col_dx_F5, 'Beam_top_F5': Beam_top_F5, 'Beam_bot_F5': Beam_bot_F5}
    #     F6 = {'Col_sx_F6': Col_sx_F6, 'Col_dx_F6': Col_dx_F6, 'Beam_top_F6': Beam_top_F6, 'Beam_bot_F6': Beam_bot_F6}
    
    #     return Push_results, F1, F2, F3, F4, F5, F6
    
     
    #%% Define+Perform the pushover analysis
    def push_analysis(self,case_an=0):
        
        globals().update(self.CLT)
              
        ops.loadConst('-time', 0.0)
        maxNumIter = 1000
        tol = 2.5
         
        # Set lateral load pattern with a Linear TimeSeries
        ops.timeSeries('Linear', 2)
        ops.pattern('Plain', 2, 2)
        # Create nodal loads at top of the columns
        ops.load(int(Col1['tag'][-1]), 0.5, 0.0, 0.0, 0.0, 0.0,0.0)
        ops.load(int(Col2['tag'][-1]), 0.5, 0.0, 0.0, 0.0, 0.0,0.0)

        ops.wipeAnalysis()
        ops.constraints('Transformation')
        ops.numberer('RCM')
        # ops.system('UmfPack')
        ops.system('BandGen')
        ops.test('EnergyIncr', tol, maxNumIter)
        ops.algorithm('KrylovNewton')        
        ops.integrator('DisplacementControl', int(Col2['tag'][-1]), 1, Dincr)
        ops.analysis('Static')


      #%% Get pushover analysis Results
                 
        Push_results = dict()
        F1 = dict()
        F2 = dict() 
        F3 = dict()
        F4 = dict()
        F5 = dict() 
        F6 = dict()
        
        Nsteps = int (Dmax / Dincr)   
        data = np.zeros((Nsteps+1,2))
        Col_sx_F1 = np.zeros((Nsteps+1, len(Col1['tag'])-1))
        Col_dx_F1 = np.zeros((Nsteps+1, len(Col2['tag'])-1))
        Beam_top_F1 = np.zeros((Nsteps+1, len(Beam1['tag'])-1))
        Beam_bot_F1 = np.zeros((Nsteps+1, len(Beam2['tag'])-1))

        Col_sx_F2 = np.zeros((Nsteps+1, len(Col1['tag'])-1))
        Col_dx_F2 = np.zeros((Nsteps+1, len(Col2['tag'])-1))
        Beam_top_F2 = np.zeros((Nsteps+1, len(Beam1['tag'])-1))
        Beam_bot_F2 = np.zeros((Nsteps+1, len(Beam2['tag'])-1))

        Col_sx_F3 = np.zeros((Nsteps+1, len(Col1['tag'])-1))
        Col_dx_F3 = np.zeros((Nsteps+1, len(Col2['tag'])-1))
        Beam_top_F3 = np.zeros((Nsteps+1, len(Beam1['tag'])-1))
        Beam_bot_F3 = np.zeros((Nsteps+1, len(Beam2['tag'])-1))
        
        Col_sx_F4 = np.zeros((Nsteps+1, len(Col1['tag'])-1))
        Col_dx_F4 = np.zeros((Nsteps+1, len(Col2['tag'])-1))
        Beam_top_F4 = np.zeros((Nsteps+1, len(Beam1['tag'])-1))
        Beam_bot_F4 = np.zeros((Nsteps+1, len(Beam2['tag'])-1))
        
        Col_sx_F5 = np.zeros((Nsteps+1, len(Col1['tag'])-1))
        Col_dx_F5 = np.zeros((Nsteps+1, len(Col2['tag'])-1))
        Beam_top_F5 = np.zeros((Nsteps+1, len(Beam1['tag'])-1))
        Beam_bot_F5 = np.zeros((Nsteps+1, len(Beam2['tag'])-1))
        
        Col_sx_F6 = np.zeros((Nsteps+1, len(Col1['tag'])-1))
        Col_dx_F6 = np.zeros((Nsteps+1, len(Col2['tag'])-1))
        Beam_top_F6 = np.zeros((Nsteps+1, len(Beam1['tag'])-1))
        Beam_bot_F6 = np.zeros((Nsteps+1, len(Beam2['tag'])-1))
                   
        link_beam1_def = np.zeros((Nsteps+1,((len(Link3['tag'])-2)*2)+1)) 
        link_beam2_def = np.zeros((Nsteps+1,((len(Link4['tag'])-2)*2)+1)) 
        link_col1_def = np.zeros((Nsteps+1,((len(Link1['tag'])-2)*2)+1))
        link_col2_def = np.zeros((Nsteps+1,((len(Link2['tag'])-2)*2)+1))
         
        link_beam1_f = np.zeros((Nsteps+1, 12))
        link_beam2_f = np.zeros((Nsteps+1, 12))
        link_col1_f = np.zeros((Nsteps+1, 12))
        link_col2_f = np.zeros((Nsteps+1, 12))            
        link_beam1_force = np.zeros((Nsteps+1,((len(Link3['tag'])-2)*2)+1)) 
        link_beam2_force = np.zeros((Nsteps+1,((len(Link4['tag'])-2)*2)+1)) 
        link_col1_force = np.zeros((Nsteps+1,((len(Link1['tag'])-2)*2)+1)) 
        link_col2_force = np.zeros((Nsteps+1,((len(Link2['tag'])-2)*2)+1))            
 
        truss_9999_axial = np.zeros(Nsteps+1)
        truss_9998_axial = np.zeros(Nsteps+1)
        
        truss_9999_disp = np.zeros((Nsteps+1))  # Each row: [u_node1, u_node2]
        truss_9998_disp = np.zeros((Nsteps+1))
        
                
        for j in range(Nsteps):
            #Force Displacement curve
            ok=0
            ok=ops.analyze(1)
            if ok==0:
                data[j+1,0] = ops.nodeDisp(int(Col2['tag'][-1]),1)
                data[j+1,1] = ops.getLoadFactor(2)
            #print ("Current disp:" + str (ops.nodeDisp(int(Col2['tag'][-1]),1)))
            # elif ok<0: 
            #     ops.integrator('DisplacementControl', int(Col2['tag'][-1]), 1, Dincr/10)
            #     ok=ops.analyze(10)
            #     data[j+1,0] = ops.nodeDisp(int(Col2['tag'][-1]),1)
            #     data[j+1,1] = ops.getLoadFactor(2)
            if ok<0:
                print('Warning: not converged!')
                break      
            
            progress_bar(j,Nsteps-1,prefix='Solution_case n.'+ str(case_an) + ':')

            truss_9999_axial[j+1] = ops.eleResponse(9999, 'axialForce')[0]
            truss_9998_axial[j+1] = ops.eleResponse(9998, 'axialForce')[0]
                    
            # For 9999
            uA_9999 = ops.nodeDisp(int(Col1['tag'][0]))
            uB_9999 = ops.nodeDisp(int(Col2['tag'][-1]))
            # For 9998
            uA_9998 = ops.nodeDisp(int(Col2['tag'][0]))
            uB_9998 = ops.nodeDisp(int(Col1['tag'][-1]))
            
            # Store [ux, uz] of each node
            truss_9999_disp[j+1] = ops.eleResponse(9999,'deformations')[0]
            truss_9998_disp[j+1] = ops.eleResponse(9998,'deformations')[0]
   
            #Beam and Column shear   
            for i in range (len(Col1['tag'])-1):
                Col_sx_F1[j+1,i] = ops.eleForce(int(Col1['tag'][i]),1)
                Col_dx_F1[j+1,i] = ops.eleForce(int(Col2['tag'][i]),1)
                Col_sx_F2[j+1,i] = ops.eleForce(int(Col1['tag'][i]),2)
                Col_dx_F2[j+1,i] = ops.eleForce(int(Col2['tag'][i]),2)
                Col_sx_F3[j+1,i] = ops.eleForce(int(Col1['tag'][i]),3)
                Col_dx_F3[j+1,i] = ops.eleForce(int(Col2['tag'][i]),3)
                Col_sx_F4[j+1,i] = ops.eleForce(int(Col1['tag'][i]),4)
                Col_dx_F4[j+1,i] = ops.eleForce(int(Col2['tag'][i]),4)
                Col_sx_F5[j+1,i] = ops.eleForce(int(Col1['tag'][i]),5)
                Col_dx_F5[j+1,i] = ops.eleForce(int(Col2['tag'][i]),5)
                Col_sx_F6[j+1,i] = ops.eleForce(int(Col1['tag'][i]),6)
                Col_dx_F6[j+1,i] = ops.eleForce(int(Col2['tag'][i]),6)
             
                
            for i in range (len(Beam1['tag'])-1):
                Beam_top_F1[j+1,i] = ops.eleForce(int(Beam1['tag'][i]),1)
                Beam_bot_F1[j+1,i] = ops.eleForce(int(Beam2['tag'][i]),1)
                Beam_top_F2[j+1,i] = ops.eleForce(int(Beam1['tag'][i]),2)
                Beam_bot_F2[j+1,i] = ops.eleForce(int(Beam2['tag'][i]),2)
                Beam_top_F3[j+1,i] = ops.eleForce(int(Beam1['tag'][i]),3)
                Beam_bot_F3[j+1,i] = ops.eleForce(int(Beam2['tag'][i]),3)
                Beam_top_F4[j+1,i] = ops.eleForce(int(Beam1['tag'][i]),4)
                Beam_bot_F4[j+1,i] = ops.eleForce(int(Beam2['tag'][i]),4)
                Beam_top_F5[j+1,i] = ops.eleForce(int(Beam1['tag'][i]),5)
                Beam_bot_F5[j+1,i] = ops.eleForce(int(Beam2['tag'][i]),5)
                Beam_top_F6[j+1,i] = ops.eleForce(int(Beam1['tag'][i]),6)
                Beam_bot_F6[j+1,i] = ops.eleForce(int(Beam2['tag'][i]),6)
                
                   
            #Screw force deformation    
            if CLTpanel == 'yes':
                if beamOnly== "yes":
                    for k in range (1,len(Link3['tag'])-1):
                        #link_beam1_def[j+1,(k+(k-1),k+k)] = ops.eleResponse(int(Link3['tag'][k]),"deformation")    
                        #link_beam2_def[j+1,(k+(k-1),k+k)] = ops.eleResponse(int(Link4['tag'][k]),"deformation")   
                        link_beam1_def[j+1,(k+(k-1),k+k)] = np.concatenate((np.array([[(ops.nodeDisp(int(Link3['i'][k]))[0]-ops.nodeDisp(int(Link3['j'][k]))[0])]]),np.array([[(ops.nodeDisp(int(Link3['i'][k]))[2]-ops.nodeDisp(int(Link3['j'][k]))[2])]])  ),axis=1)
                        link_beam2_def[j+1,(k+(k-1),k+k)] = np.concatenate((np.array([[(ops.nodeDisp(int(Link4['i'][k]))[0]-ops.nodeDisp(int(Link4['j'][k]))[0])]]),np.array([[(ops.nodeDisp(int(Link4['i'][k]))[2]-ops.nodeDisp(int(Link4['j'][k]))[2])]])  ),axis=1)
                    
                        link_beam1_f[j+1,:] = ops.eleResponse(int(Link3['tag'][k]),"force")
                        link_beam2_f[j+1,:] = ops.eleResponse(int(Link4['tag'][k]),"force")
                        link_beam1_force[j+1,(k+(k-1),k+k)] = link_beam1_f[j+1,(0,2)]
                        link_beam2_force[j+1,(k+(k-1),k+k)] = link_beam2_f[j+1,(0,2)]                      
                    screw_beam = {'link_beam_top_def' : link_beam1_def, 'link_beam_bot_def' : link_beam2_def,'link_beam_top_force' : link_beam1_force, 'link_beam_bot_force' : link_beam2_force} 
                else: 
                    for k in range (1,len(Link3['tag'])-1):
                        #link_beam1_def[j+1,(k+(k-1),k+k)] = ops.eleResponse(int(Link3['tag'][k]),"deformation")    
                        #link_beam2_def[j+1,(k+(k-1),k+k)] = ops.eleResponse(int(Link4['tag'][k]),"deformation")                        
                        link_beam1_def[j+1,(k+(k-1),k+k)] = np.concatenate((np.array([[(ops.nodeDisp(int(Link3['i'][k]))[0]-ops.nodeDisp(int(Link3['j'][k]))[0])]]),np.array([[(ops.nodeDisp(int(Link3['i'][k]))[2]-ops.nodeDisp(int(Link3['j'][k]))[2])]])  ),axis=1)
                        link_beam2_def[j+1,(k+(k-1),k+k)] = np.concatenate((np.array([[(ops.nodeDisp(int(Link4['i'][k]))[0]-ops.nodeDisp(int(Link4['j'][k]))[0])]]),np.array([[(ops.nodeDisp(int(Link4['i'][k]))[2]-ops.nodeDisp(int(Link4['j'][k]))[2])]])  ),axis=1)

                        link_beam1_f[j+1,:] = ops.eleResponse(int(Link3['tag'][k]),"force")
                        link_beam2_f[j+1,:] = ops.eleResponse(int(Link4['tag'][k]),"force")
                        link_beam1_force[j+1,(k+(k-1),k+k)] = link_beam1_f[j+1,(0,2)]
                        link_beam2_force[j+1,(k+(k-1),k+k)] = link_beam2_f[j+1,(0,2)]
                        
                    for z in range (1,len(Link1['tag'])-1):
                        #link_col1_def[j+1,(z+(z-1),z+z)] = ops.eleResponse(int(Link1['tag'][z]),"deformation")    
                        #link_col2_def[j+1,(z+(z-1),z+z)] = ops.eleResponse(int(Link2['tag'][z]),"deformation")  
                        link_col1_def[j+1,(z+(z-1),z+z)] = np.concatenate((np.array([[(ops.nodeDisp(int(Link1['i'][z]))[0]-ops.nodeDisp(int(Link1['j'][z]))[0])]]),np.array([[(ops.nodeDisp(int(Link1['i'][z]))[2]-ops.nodeDisp(int(Link1['j'][z]))[2])]])  ),axis=1)
                        link_col2_def[j+1,(z+(z-1),z+z)] = np.concatenate((np.array([[(ops.nodeDisp(int(Link2['i'][z]))[0]-ops.nodeDisp(int(Link2['j'][z]))[0])]]),np.array([[(ops.nodeDisp(int(Link2['i'][z]))[2]-ops.nodeDisp(int(Link2['j'][z]))[2])]])  ),axis=1)
            
                        link_col1_f[j+1,:] = ops.eleResponse(int(Link1['tag'][z]),"force")
                        link_col2_f[j+1,:] = ops.eleResponse(int(Link2['tag'][z]),"force")
                        link_col1_force[j+1,(z+(z-1),z+z)] = link_col1_f[j+1,(0,2)]
                        link_col2_force[j+1,(z+(z-1),z+z)] = link_col2_f[j+1,(0,2)]
                   
                    screw_beam = {'link_beam_top_def' : link_beam1_def, 'link_beam_bot_def' : link_beam2_def,'link_beam_top_force' : link_beam1_force, 'link_beam_bot_force' : link_beam2_force} 
                    screw_col = {'link_col_left_def' : link_col1_def, 'link_col_right_def' : link_col2_def, 'link_col_left_force' : link_col1_force, 'link_col_right_force' : link_col2_force} 

            Push_results = {'ForceDisp' : data[:,:]}
            F1= {'Col_sx_F1' : Col_sx_F1, 'Col_dx_F1' : Col_dx_F1, 'Beam_top_F1' : Beam_top_F1, 'Beam_bot_F1' : Beam_bot_F1} 
            F2= {'Col_sx_F2' : Col_sx_F2, 'Col_dx_F2' : Col_dx_F2, 'Beam_top_F2' : Beam_top_F2, 'Beam_bot_F2' : Beam_bot_F2}   
            F3= {'Col_sx_F3' : Col_sx_F3, 'Col_dx_F3' : Col_dx_F3, 'Beam_top_F3' : Beam_top_F3, 'Beam_bot_F3' : Beam_bot_F3}
            F4= {'Col_sx_F4' : Col_sx_F4, 'Col_dx_F4' : Col_dx_F4, 'Beam_top_F4' : Beam_top_F4, 'Beam_bot_F4' : Beam_bot_F4} 
            F5= {'Col_sx_F5' : Col_sx_F5, 'Col_dx_F5' : Col_dx_F5, 'Beam_top_F5' : Beam_top_F5, 'Beam_bot_F5' : Beam_bot_F5}   
            F6= {'Col_sx_F6' : Col_sx_F6, 'Col_dx_F6' : Col_dx_F6, 'Beam_top_F6' : Beam_top_F6, 'Beam_bot_F6' : Beam_bot_F6}
 
    
        if CLTpanel == 'no':
            truss_data = {
                'truss_9999_axial': truss_9999_axial,
                'truss_9998_axial': truss_9998_axial,
                'truss_9999_disp': truss_9999_disp,
                'truss_9998_disp': truss_9998_disp
            }
            return Push_results, F1, F2, F3, F4, F5, F6, truss_data, Col1, Col2
        
        elif CLTpanel == 'yes' and beamOnly== "yes":                 
            return Push_results, F1, F2, F3, F4, F5, F6, screw_beam
        elif CLTpanel == 'yes' and beamOnly== "no": 
            return Push_results, F1, F2, F3, F4, F5, F6, screw_beam, screw_col
             
          
    #%% Define Plot functions           
    
    def plot_model(self):
        opsv.plot_model(gauss_points=False, element_labels=0)
        plt.show()
       
    def plot_defo(self):
        opsv.plot_defo(endDispFlag=0)
        plt.show()
    
    @staticmethod
    def plot_fiber(dic):   
        matcolor = ['gold', 'lightgrey', 'r']
        opsv.plot_fiber_section(dic, matcolor=matcolor)
        plt.axis('equal')
        plt.show()   

    @staticmethod
    def plot_screw(disp,deformation):
        plt.figure()
        plt.grid(color= 'silver', linestyle='--', linewidth=1)
        for i in range (1,int((len(deformation[1])+1)/2 )):
            plt.plot(disp,((deformation[:,(i+(i-1))]**2)+(deformation[:,(i+i)]**2)**0.5), label = 'screw' + str(i))
        plt.xlabel('Displacement [mm]')
        plt.ylabel('Screw deformation')
        plt.legend ()
        plt.show()

    @staticmethod
    def plot_push(disp,force):
        plt.grid(color= 'silver', linestyle='--', linewidth=1) 
        plt.plot(disp, force/1000, linewidth=1.5, linestyle='-', label = 'case', color = 'slateblue')
        plt.xlabel('Displacement [mm]')
        plt.ylabel('Force [KN]' )
        #plt.legend ()
        plt.show()
  
    @staticmethod
    def save_results(varName,var,FileName):
        varName = pd.DataFrame(var)
        varName.to_csv('resultsLink/'+str(FileName)+'.csv')        

    @staticmethod
    def save_Push(varName,var,FileName):
        varName = pd.DataFrame(var)
        varName.to_csv('results/'+str(FileName)+'.csv')  

    @staticmethod
    def save_Shear(varName,var,FileName):
        varName = pd.DataFrame(var)
        varName.to_csv('resultsEle/'+str(FileName)+'.csv')  
        
#%% Create the function for the progress bar
'''
def progress_bar(now,
                 total,
                 length= 40,
                 prefix= 'progress:'):
    #%%Show the current progress of the loop.
    num = int(now/total*length)
    N_per = ('%.2f' % (now / total * 100))
    if (now==0):
        print('\n'+prefix+' %6s%% ' % N_per, end='')
    else:
        print('\r'+prefix+' %6s%% ' % N_per, end='')
    print('['+'*'*num+'-'*(length - num)+']', end='')
'''  

def progress_bar(now, total, length=40, prefix='progress:'):
    '''Show the current progress of the loop.'''
    num = int(now / total * length)
    N_per = '%.2f' % (now / total * 100)
    bar = '[' + '*' * num + '-' * (length - num) + ']'
    print('\r' + prefix + ' %6s%% %s' % (N_per, bar), end='', flush=True)

              