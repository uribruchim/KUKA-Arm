import csv
import numpy as np

PATH = '/home/lab/calibration_points.csv'

camera = []
base = []
ids = []

with open(PATH, newline='') as f:
    reader = csv.DictReader(f)

    for row in reader:
        point_id = int(row['point_id'])

        # Point 1 was collected with the old workflow - exclude it
        if point_id == 1:
            continue

        ids.append(point_id)

        camera.append([
            float(row['camera_x']),
            float(row['camera_y']),
            float(row['camera_z'])
        ])

        base.append([
            float(row['base_x']),
            float(row['base_y']),
            float(row['base_z'])
        ])

A = np.array(camera)
B = np.array(base)

centroid_A = A.mean(axis=0)
centroid_B = B.mean(axis=0)

AA = A - centroid_A
BB = B - centroid_B

H = AA.T @ BB

U, S, Vt = np.linalg.svd(H)

R = Vt.T @ U.T

if np.linalg.det(R) < 0:
    Vt[-1, :] *= -1
    R = Vt.T @ U.T

t = centroid_B - R @ centroid_A

predicted = (R @ A.T).T + t
errors = np.linalg.norm(predicted - B, axis=1)

print()
print('======================================')
print('CAMERA COLOR OPTICAL -> BASE_LINK')
print('======================================')

print()
print('Rotation matrix R:')
print(R)

print()
print('Translation t [m]:')
print(t)

print()
print('Per-point errors:')
for point_id, error in zip(ids, errors):
    print(f'Point #{point_id}: {error*1000:.2f} mm')

print()
print(f'Mean error: {errors.mean()*1000:.2f} mm')
print(f'RMS error:  {np.sqrt(np.mean(errors**2))*1000:.2f} mm')
print(f'Max error:  {errors.max()*1000:.2f} mm')

print()
print('Homogeneous transform:')
T = np.eye(4)
T[:3, :3] = R
T[:3, 3] = t
print(T)
print()
