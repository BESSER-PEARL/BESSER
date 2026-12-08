def calculate_center_point(bounds):
    """Calculate the center point of an element based on its bounds."""
    return {
        'x': bounds['x'] + bounds['width'] / 2,
        'y': bounds['y'] + bounds['height'] / 2
    }

def determine_connection_direction(source_bounds, target_bounds):
    """Determine the best connection directions between two elements."""
    source_center = calculate_center_point(source_bounds)
    target_center = calculate_center_point(target_bounds)

    dx = target_center['x'] - source_center['x']
    dy = target_center['y'] - source_center['y']

    # Si les éléments sont principalement alignés horizontalement
    if abs(dx) > abs(dy):
        if dx > 0:
            return "Right", "Left"  # source à gauche du target
        else:
            return "Left", "Right"  # source à droite du target
    # Si les éléments sont principalement alignés verticalement
    else:
        if dy > 0:
            return "Down", "Up"    # source au-dessus du target
        else:
            return "Up", "Down"    # source en-dessous du target
