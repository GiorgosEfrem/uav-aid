

#### Calculating the AR of every sample in an array ####
def calculate_AR(samples):    
    S1 = (samples[:, 3] + samples[:, 4]) * (samples[:, 1] - samples[:, 0])
    S2 = (samples[:, 2] + samples[:, 3]) * samples[:, 0]
    S = S1 + S2
    return ((2 * samples[:, 1])**2) / S



################################ MAC CALCULATION ################################
def calculate_MAC(samples):

    span = [samples[:, 0], samples[:, 1]]
    chords = [samples[:, 2], samples[:, 3], samples[:, 4]]

    span_ = [span[0], span[1] - span[0]]

    half_wing_S = ((chords[0] + chords[1]) * span[0] / 2) + ((chords[1] + chords[2]) * (span[1] - span[0]) / 2)
    

    mac_section = []
    percentage_of_section = []

    for section in range(2):

        lamda = chords[section + 1] / chords[section]

        mac_section.append((2 / 3) * chords[section] * (1 + lamda + lamda**2) / (1 + lamda))

        section_area = (chords[section] + chords[section + 1]) * span_[section] / 2

        percentage_of_section.append(section_area / half_wing_S)

    mac = sum(chord * percentage
              for chord, percentage
              in zip(mac_section, percentage_of_section)
              )

    return mac