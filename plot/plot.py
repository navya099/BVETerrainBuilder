import numpy as np
import pyvista as pv


class MeshPlotter:
    @staticmethod
    def plot_multiple_meshes(meshes_with_colors, title=None):
        """
        meshes_with_colors: [(vertices, faces, color, name, *uv), ...]
        이제 튜플 뒤에 UV 데이터가 있든 없든(4개든 5개든) 터지지 않습니다.
        """
        plotter = pv.Plotter(title=title) if title else pv.Plotter()

        for item in meshes_with_colors:
            # 튜플의 길이에 상관없이 앞의 4개 핵심 인자만 쏙 뽑아옵니다.
            vertices = item[0]
            faces = item[1]
            color = item[2]
            name = item[3]

            # PyVista faces 형식으로 변환
            if len(faces) == 0:
                continue  # 옆 트랙에 맞춰 모두 줄어든 사면 등
            faces_pv = np.hstack([[3, *f] for f in faces])
            pv_mesh = pv.PolyData(vertices, faces_pv)

            # (선택 사항) 만약 PyVista 시각화 창에서도 UV 텍스처를 입혀서 보고 싶다면
            # item의 길이가 5이고 마지막 인자가 None이 아닐 때 처리하는 로직을 여기에 더할 수도 있습니다.

            plotter.add_mesh(pv_mesh, color=color, show_edges=True, opacity=0.7, label=name)

        plotter.add_legend()
        plotter.show()
