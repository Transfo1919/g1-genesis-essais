import xml.etree.ElementTree as ET
import shutil

SRC = "assets/robot/unitree_g1/g1_29dof_simple_collision.urdf"
DST = "assets/robot/unitree_g1/g1_29dof_rh56e2_hands.urdf"

shutil.copy(SRC, DST)

tree = ET.parse(DST)
root = tree.getroot()

HAND_MASS = 0.7
LX, LY, LZ = 0.20, 0.09, 0.05
BOX_ORIGIN_X = 0.10

Ixx = HAND_MASS / 12 * (LY**2 + LZ**2)
Iyy = HAND_MASS / 12 * (LX**2 + LZ**2)
Izz = HAND_MASS / 12 * (LX**2 + LY**2)

for link_name in ["left_rubber_hand", "right_rubber_hand"]:
    link = root.find(f".//link[@name='{link_name}']")
    if link is None:
        print(f"ATTENTION: lien {link_name} introuvable")
        continue

    mass_elem = link.find("inertial/mass")
    mass_elem.set("value", str(HAND_MASS))

    inertia_elem = link.find("inertial/inertia")
    inertia_elem.set("ixx", f"{Ixx:.8f}")
    inertia_elem.set("ixy", "0")
    inertia_elem.set("ixz", "0")
    inertia_elem.set("iyy", f"{Iyy:.8f}")
    inertia_elem.set("iyz", "0")
    inertia_elem.set("izz", f"{Izz:.8f}")

    origin_elem = link.find("inertial/origin")
    origin_elem.set("xyz", f"{BOX_ORIGIN_X} 0 0")

    collision = ET.SubElement(link, "collision")
    origin = ET.SubElement(collision, "origin")
    origin.set("xyz", f"{BOX_ORIGIN_X} 0 0")
    origin.set("rpy", "0 0 0")
    geometry = ET.SubElement(collision, "geometry")
    box = ET.SubElement(geometry, "box")
    box.set("size", f"{LX} {LY} {LZ}")

    print(f"{link_name} : masse -> {HAND_MASS}kg, collision boîte {LX}x{LY}x{LZ}m ajoutée")

tree.write(DST, xml_declaration=True, encoding="utf-8")
print(f"\nURDF sauvegardé : {DST}")
