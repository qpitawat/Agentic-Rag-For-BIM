# Thai Excel header -> English name

THAI_TO_ENGLISH: dict[str, str] = {
    "จำนวน": "quantity",            # จำนวน
    "ชนิด":"type",                # ชนิด
    "ชนิดสารทำความเย็น": "refrigerant_type",  # ชนิดสารทำความเย็น
    "ชั้น":"floor",               # ชั้น
    "ชื่อกล้อง":"camera_id",           # ชื่อกล้อง
    "ชื่ออุปกรณ์": "equipment_name",  # ชื่ออุปกรณ์
    "ปีที่ติดตั้ง": "installation_year",  # ปีที่ติดตั้ง
    "ยี่ห้อ":                  "brand",               # ยี่ห้อ
    "รหัสลิฟต์": "lift_id",             # รหัสลิฟต์
    "รหัสแอร์":       "ac_id",               # รหัสแอร์
    "รุ่น":                                "model",               # รุ่น
    "ลำดับ":                          "sequence",            # ลำดับ
    "เลขอุปกรณ์": "equipment_number",  # เลขอุปกรณ์
    "โมเดล":                          "model",               # โมเดล
}

# raw property name -> canonical snake_case name (many to one)

PROPERTY_CANONICAL: dict[str, str] = {
    # Cooling / HVAC
    "BTU":                                          "cooling_capacity_btu",
    "btu":                                          "cooling_capacity_btu",
    "Cooling Capacity":                             "cooling_capacity_btu",
    "cooling_capacity":                             "cooling_capacity_btu",
    "cooling_capacity_btu":                         "cooling_capacity_btu",
    "refrigerant_type":                             "refrigerant_type",
    "ACU":                                          "acu_id",
    "acu_id":                                       "acu_id",
    "Link unit":                                    "linked_unit",
    "linked_unit":                                  "linked_unit",
    # Identification
    "Typemark":                                     "type_mark",
    "Type Mark":                                    "type_mark",
    "type_mark":                                    "type_mark",
    "Model":                                        "model",
    "model":                                        "model",
    # The mixed Thai/English key seen in real data: "Specification (Model/รุ่น)"
    "Specification (Model/รุ่น)": "specification",
    "Specification":                                "specification",
    "specification":                                "specification",
    # Generic equipment fields
    "type":                                         "type",
    "brand":                                        "brand",
    "floor":                                        "floor",
    "quantity":                                     "quantity",
    "sequence":                                     "sequence",
    "equipment_name":                               "equipment_name",
    "equipment_number":                             "equipment_number",
    "equipment_id":                                 "equipment_id",
    "installation_year":                            "installation_year",
    "camera_id":                                    "camera_id",
    "ac_id":                                        "ac_id",
    "lift_id":                                      "lift_id",
    # System grouping (from Excel sheet name)
    "SheetName":                                    "system_category",
    "system_category":                              "system_category",
}

# IFC entity type → Brick Schema v1.3 class name

IFC_TO_BRICK: dict[str, str] = {
    # HVAC
    "IfcAirTerminal":                "Air_Terminal",
    "IfcCoil":                       "Coil",
    "IfcChiller":                    "Chiller",
    "IfcCoolingTower":               "Cooling_Tower",
    "IfcPump":                       "Pump",
    "IfcFan":                        "Fan",
    "IfcBoiler":                     "Boiler",
    "IfcHeatExchanger":              "Heat_Exchanger",
    "IfcTank":                       "Tank",
    "IfcValve":                      "Valve",
    "IfcDuctSegment":                "Duct",
    "IfcPipeSegment":                "Pipe",
    "IfcFlowTerminal":               "HVAC_Terminal",   # refined by system_category
    "IfcUnitaryEquipment":           "AHU",
    "IfcFlowController":             "Flow_Controller",
    "IfcSpaceHeater":                "Space_Heater",
    "IfcDistributionPort":           "Distribution_Port",
    # Electrical
    "IfcLamp":                       "Luminaire",
    "IfcLightFixture":               "Luminaire",
    "IfcElectricDistributionPoint":  "Electrical_Panel",
    # Sensors / Controls
    "IfcSensor":                     "Sensor",
    "IfcActuator":                   "Actuator",
    # Structural
    "IfcWall":                       "Wall",
    "IfcWallStandardCase":           "Wall",
    "IfcSlab":                       "Floor_Slab",
    "IfcBeam":                       "Beam",
    "IfcColumn":                     "Column",
    "IfcMember":                     "Structural_Member",
    "IfcDoor":                       "Door",
    "IfcWindow":                     "Window",
    "IfcStair":                      "Stair",
    "IfcStairFlight":                "Stair",
    "IfcRoof":                       "Roof",
    "IfcRailing":                    "Railing",
    "IfcCovering":                   "Covering",
    "IfcCurtainWall":                "Curtain_Wall",
    "IfcPlate":                      "Plate",
    "IfcOpeningElement":             "Opening",
    # Spatial
    "IfcBuilding":                   "Building",
    "IfcBuildingStorey":             "Floor",
    "IfcSite":                       "Site",
    # Generic, refined via system_category below
    "IfcBuildingElementProxy":       "Equipment",
    "ExcelDataOnly":                 "Equipment",
}

# Brick classes that can be refined using system_category
_REFINEABLE_CLASSES = {"HVAC_Terminal", "Equipment"}

# system_category value → refined Brick class (project-specific; extend as needed)
SYSTEM_CATEGORY_TO_BRICK: dict[str, str] = {
    "AC_Split": "Fan_Coil_Unit",
    "AC_VRV":   "VRF_Terminal_Unit",
    "CCTV":     "Camera",
    "Lift":     "Elevator",
    "Pump":     "Pump",
    "Fire":     "Fire_Alarm",
    "Light":    "Luminaire",
    "MDB":      "Electrical_Panel",
}


# IFC relationship -> Cypher relationship name (Brick-style verbs, kept short)

IFC_RELATION_TO_CYPHER: dict[str, str] = {
    # Spatial containment
    "IFCRELCONTAINEDINSPATIALSTRUCTURE": "LOCATED_IN",
    "IFCRELAGGREGATES":                  "PART_OF",
    "IFCRELASSOCIATES":                  "ASSOCIATED_WITH",
    # MEP / system connectivity
    "IFCRELCONNECTSELEMENTS":            "CONNECTED_TO",
    "IFCRELCONNECTSPATHELEMENTS":        "CONNECTED_TO",
    "IFCRELCONNECTSPORTS":               "CONNECTED_TO",
    "IFCRELCONNECTSWITHREALIZINGELEMENTS": "CONNECTED_TO",
    "IFCRELFLOWSTHROUGH":                "FLOWS_THROUGH",
    "IFCRELSERVICESBUILDINGS":           "SERVES",
    "IFCRELREFERENCEDELEMENT":           "REFERENCES",
    # Property assignment
    "IFCRELDEFINESBYPROPERTIES":         "HAS_PROPERTY",
    "IFCRELDEFINESBYTYPE":               "HAS_PROPERTY",
    "EXCEL_PROPERTY_SET":                "HAS_PROPERTY",
}


def normalize_relation_type(raw_rel: str) -> str:
    """Map a raw IFC relation name to a canonical Cypher relationship type."""
    return IFC_RELATION_TO_CYPHER.get(raw_rel.upper(), raw_rel)


# public functions

def normalize_property_key(raw_key: str) -> str:
    key = raw_key.strip()
    if key.startswith("Excel."):
        key = key[6:].strip()
    key = THAI_TO_ENGLISH.get(key, key)
    key = PROPERTY_CANONICAL.get(key, key)
    return key


def normalize_properties(raw_properties: dict) -> dict:
    normalized: dict = {}
    for raw_key, prop_data in raw_properties.items():
        canonical = normalize_property_key(raw_key)
        if canonical in normalized:
            existing = normalized[canonical]
            if existing.get("relation_type", "").startswith("IFC"):
                continue
            if existing.get("value") and not prop_data.get("value"):
                continue
        normalized[canonical] = prop_data.copy()
    return normalized


def resolve_brick_class(ifc_type: str, properties: dict) -> str:
    brick = IFC_TO_BRICK.get(ifc_type, "Equipment")
    if brick in _REFINEABLE_CLASSES:
        # properties are nested by property set, so search every pset for system_category
        system_cat = ""
        for pset_props in properties.values():
            if isinstance(pset_props, dict) and pset_props.get("system_category"):
                system_cat = pset_props["system_category"]
                break
        refined = SYSTEM_CATEGORY_TO_BRICK.get(system_cat)
        if refined:
            return refined
    return brick


def resolve_hvac_unit_role(ac_id: str) -> str:
    code = (ac_id or "").strip().upper()
    if not code:
        return ""
    return "outdoor" if code.startswith("ACU") else "indoor"
