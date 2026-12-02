#IMPORTS
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import callables
import scipy as sp
from scipy.integrate import odeint
import numpy as np
from scipy.stats import qmc
import sympy as sp

'''
    DATA POINTS FOR FITTING
'''
x_coords = np.array( [ 0, 15, 30, 45, 60, 75, 90, 105, 120 ] )
y_coords = np.array( [ 40000, 44000, 48000, 52500, 50000, 54500, 56750, 58000, 60000 ] )

'''
    INITIAL EQUATION PARAMETERS
    - Provides intial values for ODEs, remain unaltered by sliders
    - lambda_p: colon cell population
    - lambda_c: cancer cell population
    - lambda_i: immune cell population
    - beta: rate of carcinogenesis scaled by immune cells
    - alpha_c: rate of immune cell activation by cancer cells
    - alpha_i: immune cell impact on death of cancer cells
    - S_pc: death rate of cancer cells
    - S_pn: death rate of normal cells
    - S_i: death rate of immune cells
    - r: rate that normal cells exit
'''

lambda_p = 5
lambda_c = 2 # gathered from averages in Data Driven Mathematical Model of Colon Cancer Progression, C bar_0
lambda_i = 0.5
beta = 2e-8
alpha_c = .5
alpha_i = .2
S_pc = 1.03e-3 #gathered from averages in Data Driven Mathematical Model of Colon Cancer Progression, avg of delta_c
S_pn = 6.52e-3 #gathered from averages in Data Driven Mathematical Model of Colon Cancer Progression, avg of delta_n
S_i = 5e-2 
r = 1.8

'''
    DYNAMIC COUNTERPARTS FOR EQUATION PARAMETERS
    - Stores dynamic values for external calculations, altered by sliders
    - lambda_p: colon cell population
    - lambda_c: cancer cell population
    - lambda_i: immune cell population
    - beta: rate of carcinogenesis scaled by immune cells
    - alpha_c: rate of immune cell activation by cancer cells
    - alpha_i: immune cell impact on death of cancer cells
    - S_pc: death rate of cancer cells
    - S_pn: death rate of normal cells
    - S_i: death rate of immune cells
    - r: rate that normal cells exit
'''

dyn_lambda_p = 5
dyn_lambda_c = 2
dyn_lambda_i = 0.5
dyn_beta = 2e-8
dyn_alpha_c = 0.5
dyn_alpha_i = 0.2
dyn_S_pc = 1.03e-3
dyn_S_pn = 6.52e-3
dyn_S_i = 5e-2
dyn_r = 1.8

dyn_params = [ dyn_lambda_p, dyn_lambda_c, dyn_lambda_i, dyn_beta, dyn_alpha_c, dyn_alpha_i, dyn_S_pc, dyn_S_pn, dyn_S_i, dyn_r ]

dyn_params_names = [ 'dyn_lambda_p', 'dyn_lambda_c', 'dyn_lambda_i', 'dyn_beta', 'dyn_alpha_c', 'dyn_alpha_i', 'dyn_S_pc', 'dyn_S_pn', 'dyn_S_i', 'dyn_r' ]

'''
    MODEL FUNCTIONS
    - Passes state vector x of type list 
    - Passes time t of type float
    - Returns value of type list of all ODEs
'''

def odes(x: list, t: float) -> list: 

    P_n = x[ 0 ]
    P_c = x[ 1 ]
    I   = x[ 2 ] 
    D_c = x[ 3 ]

    dP_ndt = lambda_p - ( beta * I * P_n ) - ( S_pn * P_n )
    dP_cdt = ( lambda_c * P_c ) + ( beta * I * P_n ) - ( alpha_i * I * P_c ) - ( S_pc * P_c )
    dIdt   = lambda_i + ( alpha_c * P_c ) - ( S_i * I )
    dD_cdt = ( S_pc * P_c ) + ( alpha_i * I * P_c ) - ( r * I * D_c )
    

    return [ dP_ndt, dP_cdt, dIdt, dD_cdt ]

'''
    POSSIBLE NEW PARAMETERS/ODE CONFIGURATIONS
'''

'''
    DEFINE INITIAL CONDITIONS FOR POPULATIONS
    - x_0 = [P_n, P_c, I, D_c]
'''

x_0 = [ 1.75e5, 5.3e-3, 10, 0 ] 

t = np.linspace( 0,120,1000 )
x = odeint( odes, x_0, t ) #how does this pass x_0 into odes?? <------------------!!!! WHAAAAAAAAAAAAAAAAAAAAAAAA

P_n = x[ :,0 ]
P_c = x[ :,1 ]
I   = x[ :,2 ]
D_c = x[ :,3 ]

#Define Cancer
C = P_c + D_c

fig_plot = plt.figure( figsize = ( 13 , 7 ) )
plot_grid = fig_plot.add_gridspec( 2, 3 )
axs_plot = np.array([
    [ fig_plot.add_subplot( plot_grid[ 0, 0 ] ), fig_plot.add_subplot( plot_grid[ 0, 1 ] ) ],
    [ fig_plot.add_subplot( plot_grid[ 1, 0 ] ), fig_plot.add_subplot( plot_grid[ 1, 1 ] ) ],
])
ax_sensitivity = fig_plot.add_subplot( plot_grid[ :, 2 ] )
fig_sliders = plt.figure( figsize = ( 10 , 5 ) )
fig_overlay = plt.subplots( figsize = ( 7 , 7 ) )


'''
    PLOTS FOR 4 PARAMETERS
    - Total cancer cells?
'''

plots = [
    ( axs_plot[ 0, 0 ], P_n, 'cyan', '$P_n(t)$', 'Proliferative Normal Cells' ),
    ( axs_plot[ 0, 1 ], P_c, 'olive', '$P_c(t)$', 'Proliferative Cancer Cells' ),
    ( axs_plot[ 1, 0 ], D_c, 'blue', '$D_c(t)$', 'Dead Cancer Cells' ),
    ( axs_plot[ 1, 1 ], I,   'purple', '$I(t)$', 'Immune Cells' ),
]

for ax, data, color, title, ylabel in plots:
    ax.plot( t, data, color = color )
    ax.set_title( title )
    ax.set_yscale( 'log' )
    ax.set_xlabel( '$t$' )
    ax.set_ylabel( ylabel )
    ax.grid( )
    fig_overlay[ 1 ].plot( t, data, label = title, color = color )

'''
    SLIDERS FOR COEFFICIENT ADJUSTMENT
'''

lambda_p_slider = Slider( fig_sliders.add_axes( [ 0.08, 0.8, 0.35, 0.03 ] ), label = 'lambda_p', valmin = 1, valmax = 15, valstep = 0.1, valinit = lambda_p )
lambda_c_slider = Slider( fig_sliders.add_axes( [ 0.08, 0.7, 0.35, 0.03 ] ), label = 'lambda_c', valmin = 0, valmax = 15, valstep = 0.1, valinit = lambda_c )
lambda_i_slider = Slider( fig_sliders.add_axes( [ 0.08, 0.6, 0.35, 0.03 ] ), label = 'lambda_i', valmin = 0, valmax = 10, valstep = 0.01, valinit = lambda_i )
beta_slider = Slider( fig_sliders.add_axes( [ 0.08, 0.9, 0.35, 0.03 ] ), label = 'beta', valmin = 0, valmax = 1e-7, valstep = 1e-9, valinit = beta )
alpha_c_slider = Slider( fig_sliders.add_axes( [ 0.08, 0.5, 0.35, 0.03 ] ), label = 'alpha_c', valmin = 0, valmax = 3, valstep = 0.01, valinit = alpha_c )
alpha_i_slider = Slider( fig_sliders.add_axes( [ 0.56, 0.9, 0.35, 0.03 ] ), label = 'alpha_i', valmin = 0, valmax = 3, valstep = 0.01, valinit = alpha_i )
S_pc_slider = Slider( fig_sliders.add_axes( [ 0.56, 0.8, 0.35, 0.03 ] ), label = 'S_pc', valmin = 0, valmax = 0.1, valstep = 1e-5, valinit = S_pc )
S_pn_slider = Slider( fig_sliders.add_axes( [ 0.56, 0.7, 0.35, 0.03 ] ), label = 'S_pn', valmin = 0, valmax = 1e-2, valstep = 1e-4, valinit = S_pn )
S_i_slider = Slider( fig_sliders.add_axes( [ 0.56, 0.6, 0.35, 0.03 ] ), label = 'S_i', valmin = 0, valmax = 1, valstep = 1e-3, valinit = S_i )
r_slider = Slider( fig_sliders.add_axes( [ 0.56, 0.5, 0.35, 0.03 ] ), label = 'r', valmin = 0, valmax = 5, valstep = 0.1, valinit = r )

sliders = [ lambda_p_slider, lambda_c_slider, lambda_i_slider, beta_slider, alpha_c_slider, alpha_i_slider, S_pc_slider, S_pn_slider, S_i_slider, r_slider ]
slider_vals = [ lambda_p_slider.val, lambda_c_slider.val, lambda_i_slider.val, beta_slider.val, alpha_c_slider.val, alpha_i_slider.val, S_pc_slider.val, S_pn_slider.val, S_i_slider.val, r_slider.val ]

def current_sensitivity_values( ) -> tuple[ list, float ]:
    params = [ slider.val for slider in sliders ]
    r_0 = callables.reproductive_number(
        dyn_lambda_c = lambda_c_slider.val,
        dyn_alpha_i = alpha_i_slider.val,
        dyn_alpha_c = alpha_c_slider.val,
        dyn_beta = beta_slider.val,
        dyn_lambda_p = lambda_p_slider.val,
        dyn_S_pn = S_pn_slider.val,
        dyn_S_pc = S_pc_slider.val,
        dyn_lambda_i = lambda_i_slider.val,
        dyn_S_i = S_i_slider.val,
    )
    return params, r_0

button = Button( fig_sliders.add_axes( [ 0.45, 0.05, 0.1, 0.04 ] ), 'Reset', color = 'lightgoldenrodyellow', hovercolor = '0.975' )

'''
    UPDATE FUNCTION FOR SLIDERS
    - Passes value of type float from slider
    - Updates ODEs, redraws plots
'''

def update_from_slider_value( val: float ) -> None:

    dP_ndt = lambda_p_slider.val - ( beta_slider.val * I * P_n ) - ( S_pn_slider.val * P_n )
    dP_cdt = ( lambda_c_slider.val * P_c ) + ( beta_slider.val * I * P_n ) - ( alpha_i_slider.val * I * P_c ) - ( S_pc_slider.val * P_c )
    dIdt   = lambda_i_slider.val + ( alpha_c_slider.val * P_c ) - ( S_i_slider.val * I )
    dD_cdt = ( S_pc_slider.val * P_c ) + ( alpha_i_slider.val * I * P_c ) - ( r_slider.val * I * D_c )

    axs_plot[ 0, 0 ].lines[ 0 ].set_ydata( dP_ndt )
    axs_plot[ 0, 1 ].lines[ 0 ].set_ydata( dP_cdt )
    axs_plot[ 1, 0 ].lines[ 0 ].set_ydata( dD_cdt )
    axs_plot[ 1, 1 ].lines[ 0 ].set_ydata( dIdt )
    fig_overlay[ 1 ].lines[ 0 ].set_ydata( dP_ndt )
    fig_overlay[ 1 ].lines[ 1 ].set_ydata( dP_cdt ) 
    fig_overlay[ 1 ].lines[ 2 ].set_ydata( dD_cdt )
    fig_overlay[ 1 ].lines[ 3 ].set_ydata( dIdt ) 

    fig_plot.canvas.draw_idle( )
    fig_overlay[ 0 ].canvas.draw_idle( )

    current_params, r_0 = current_sensitivity_values( )
    sensitivities = callables.r_0_sensitivity_analysis( dyn_params_names, current_params, r_0 )
    sensitivity_bars.datavalues = list( sensitivities.values( ) )
    for bar, sensitivity in zip( sensitivity_bars, sensitivities.values( ) ):
        bar.set_width( sensitivity )
    fig_plot.canvas.draw_idle( )
 
'''
    UPDATE FUNCTION FOR REPRODUCTIVE NUMBER
    - Passes value of type float from sliders
    - Updates r_0
'''

def update_reproductive_number( val: float ) -> float:
    _, r_0 = current_sensitivity_values( )
    print( f"Updated reproductive number (R_0): { r_0 }" )
    return r_0

'''
    RESET FUNCTION FOR SLIDERS
    - Resets sliders to initial values
'''

def reset_sliders( val: float ) -> None:
    for i in sliders:
        i.reset( )

def update_sensitivities( val: float ) -> dict:
    current_params, r_0 = current_sensitivity_values( )
    sensitivities = callables.r_0_sensitivity_analysis( dyn_params_names, current_params, r_0 )
    print( f"Updated sensitivities: { sensitivities }" )
    return sensitivities

for i in sliders:
    i.on_changed( update_from_slider_value )
    i.on_changed( update_reproductive_number )
    i.on_changed( update_sensitivities )

current_params, r_0 = current_sensitivity_values( )
sensitivities = callables.r_0_sensitivity_analysis( dyn_params_names, current_params, r_0 )
print( sensitivities )

sensitivity_bars = ax_sensitivity.barh( list( sensitivities.keys( ) ), list( sensitivities.values( ) ), color = 'teal' )
ax_sensitivity.set_title( 'Parameter Sensitivities' )
ax_sensitivity.set_xlabel( 'Sensitivity' )
ax_sensitivity.set_xlim( -1, 1 )
ax_sensitivity.axvline( 0, color = 'black', linewidth = 0.8 )
ax_sensitivity.grid( axis = 'x' )

button.on_clicked( reset_sliders )
plt.tight_layout( )
plt.show( )