import numpy as np

def calculate_angle(a, b, c):
    #Converting landmark coordinates into arrays
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    #Vectors based on landmark positions starting from joint b
    ba = a - b
    bc = c - b

    #Product of vector norms
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)

    #Avoids division by zero by returning None
    if denom < 1e-8:
        return None

    #Determine cosine angle taking dot product of ba & bc and dividing by denom
    cosine_angle = np.dot(ba, bc) / denom

    #Determine angle in rad using inverse cos, restrict values from -1 to 1 
    angle = np.arccos(np.clip(cosine_angle, -1, 1))

    #Return value in degrees
    return round(np.degrees(angle), 1)
