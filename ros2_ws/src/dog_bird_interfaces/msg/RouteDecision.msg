# Planner gap/route assessment (logged, shown on video overlay, and evaluated).
std_msgs/Header header
string route_id
string gap_id
float32 measured_width_m
float32 measured_drop_m
float32 foothold_score

uint8 DECISION_JUMP = 0
uint8 DECISION_REFUSE = 1
uint8 DECISION_INFEASIBLE = 2

uint8 decision
string reason
