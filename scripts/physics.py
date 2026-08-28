#################################################################################
########################## PHYSICAL PROPERTIES MODULE ###########################
#################################################################################


import math as mt


class atmosphere():
    
    #### GLOBAL PARAMETERS ####
    gamma = 1.4      # Heat capacity ratio [-]
    Ru = 287         # Universal Gas Constant [kJ/kgK]
    delta_temp = 0   # Delta Temp [K]
    
    ############################# CONSTRUCTOR #############################
    def __init__(self, Altitude):
        self.Altitude = Altitude
    
    ############################## AIR DENSITY ##############################
    def density(self):
        self.rho = 1.225 * (1 - (0.000022558 * self.Altitude))**4.2561  # Density at altitude [kg/m^3]
        return self.rho
    
    ############################## TEMPERATURE ##############################
    def temperature(self):
        self.Temp = 288.15 * (1 - (0.000022558 * self.Altitude))  # Temperature at altitude [K]
        return self.Temp
    
    ############################## PRESSURE ##############################    
    def pressure(self):
        self.density()
        self.temperature()
        self.Press = self.rho * self.Ru * self.Temp   # Pressure at altitude [Pa] 
        return self.Press
    
    ############################## DYNAMIC VISCOSITY ##############################
    def dynamic_viscosity(self):
        self.temperature()  # Calling temp_vs_alt method in order to calculate the Temperature at altitude first 
        self.mi = 1.458*10**(-6) * (self.Temp**1.5 / (110.4 + self.Temp))  # Dynamic Viscosity at altitude [N*s/m^2]
        return self.mi
    
    ############################## KINEMATIC VISCOSITY ##############################
    def kinematic_viscosity(self):
        self.dynamic_viscosity()
        self.density()
        self.ni = self.mi / self.rho  # Kinematic Viscosity at altitude [m^2 / s]
        return self.ni
    
    ############################## SPEED OF SOUND ##############################
    def speed_of_sound(self):
        self.temperature()
        self.a = mt.sqrt(self.gamma * self.Ru * self.Temp)  # [m/s]
        return self.a








##############################################################################################################
if __name__ == "__main__":
    
    altitude = 1000  # Altitude in meters
    
    # Initializing an atmosphere object
    air_1000 = atmosphere(Altitude=altitude)
    
    air_1000.density()                # Calculates Density (rho) in [kg/m**3]
    air_1000.temperature()            # Calculates Temperature (Temp) in [K]
    air_1000.dynamic_viscosity()      # Calculates Dynamic Viscosity (mi) in [N*s/m^2]
    air_1000.kinematic_viscosity()    # Calculates Kinematic Viscosity (ni) in [m**2 / s]
    air_1000.speed_of_sound()         # Calculates Speed of Sound (a) in [m/s]
    
    # Print all atmosphere attributes and their corresponding values
    print(air_1000.__dict__)