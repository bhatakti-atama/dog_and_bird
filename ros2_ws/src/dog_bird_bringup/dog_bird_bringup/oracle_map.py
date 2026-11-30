"""[ORACLE] Stand-in fused GridMap publisher (Stage 1 only; replaced in Stage 2 by real perception+fusion)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node

from grid_map_msgs.msg import GridMap
from std_msgs.msg import Float32MultiArray, MultiArrayDimension


def build_oracle_grid_map(
    scene_xml: str,
    resolution: float = 0.05,
    length_x: float = 10.0,
    length_y: float = 6.0,
    center_x: float = 4.5,
    center_y: float = 2.0,
) -> GridMap:
    """Parse terrain boxes from MJCF scene_xml and rasterize elevation, variance, and source=oracle."""
    boxes: list[tuple[float, float, float, float, float]] = []
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    for body in root.iter("body"):
        if body.attrib.get("name") == "terrain":
            for geom in body.findall("geom"):
                if geom.attrib.get("type", "box") != "box":
                    continue
                pos = [float(v) for v in geom.attrib.get("pos", "0 0 0").split()]
                size = [float(v) for v in geom.attrib.get("size", "0 0 0").split()]
                boxes.append((pos[0] - size[0], pos[0] + size[0], pos[1] - size[1], pos[1] + size[1], pos[2] + size[2]))

    rows = int(round(length_x / resolution))
    cols = int(round(length_y / resolution))
    elev_data = [-2.0] * (rows * cols)
    var_data = [1e-4] * (rows * cols)
    src_data = [3.0] * (rows * cols)  # 3.0 = ORACLE

    for c in range(cols):
        wy = (center_y + 0.5 * length_y) - (c + 0.5) * resolution
        for r in range(rows):
            wx = (center_x + 0.5 * length_x) - (r + 0.5) * resolution
            top_z = -2.0
            for x0, x1, y0, y1, ztop in boxes:
                if x0 <= wx <= x1 and y0 <= wy <= y1 and ztop > top_z:
                    top_z = ztop
            elev_data[c * rows + r] = float(top_z)

    msg = GridMap()
    msg.header.frame_id = "map"
    msg.info.resolution = float(resolution)
    msg.info.length_x = float(length_x)
    msg.info.length_y = float(length_y)
    msg.info.pose.position.x = float(center_x)
    msg.info.pose.position.y = float(center_y)
    msg.info.pose.orientation.w = 1.0
    msg.layers = ["elevation", "variance", "source"]
    msg.basic_layers = ["elevation"]

    def _arr(vals: list[float]) -> Float32MultiArray:
        a = Float32MultiArray()
        a.layout.dim = [
            MultiArrayDimension(label="column_index", size=cols, stride=rows * cols),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        a.data = vals
        return a

    msg.data = [_arr(elev_data), _arr(var_data), _arr(src_data)]
    return msg


class OracleMap(Node):
    def __init__(self) -> None:
        super().__init__("oracle_map")
        scene_xml = self.declare_parameter("scene_xml", "").get_parameter_value().string_value
        if not scene_xml:
            raise RuntimeError("oracle_map requires scene_xml parameter")
        self._map_msg = build_oracle_grid_map(scene_xml)
        self._pub = self.create_publisher(GridMap, "/fused_map", 10)
        self.create_timer(0.5, self._on_timer)
        self.get_logger().warn("[ORACLE] oracle_map active on /fused_map — DO NOT USE FOR EVIDENCE")

    def _on_timer(self) -> None:
        self._map_msg.header.stamp = self.get_clock().now().to_msg()
        self._pub.publish(self._map_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OracleMap()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
