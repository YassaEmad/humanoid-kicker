# Topic contract (owner: P10). Do not rename without telling the group.

| Topic             | Type                              | Publisher | Subscribers |
|-------------------|-----------------------------------|-----------|-------------|
| /image_raw        | sensor_msgs/Image                 | P8        | P7, P8      |
| /ball_position    | geometry_msgs/PointStamped        | P7        | P9, P12     |
| /goal_position    | geometry_msgs/PointStamped        | P8        | P9, P12     |
| /foot_target      | geometry_msgs/PointStamped        | P9        | P5          |
| /joint_commands   | sensor_msgs/JointState (5 joints) | P5        | P4, P12     |
| /joint_states     | sensor_msgs/JointState (5 joints) | P4        | P10, P12    |
| /robot_state      | std_msgs/String                   | P9        | P12         |

Joint names (in order): hip, knee, ankle, shoulder_l, shoulder_r
Positions are in metres, relative to base_link.
