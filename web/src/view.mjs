// A minimal three.js view of the simulator: the arm as a chain of links between body origins, the cube as a box, the table
// as a plane. Not part of the check: it only reads positions from the simulator (armPoints, cubeState are plain functions
// and tested in Node); createView draws them. MuJoCo and three.js are both z-up, so no axis change is needed.
export const LINKS = ['base', 'shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper', 'moving_jaw_so101_v1'];

const bodyIds = new WeakMap();
function ids(env) {
  if (!bodyIds.has(env)) {
    const { mj, model } = env;
    bodyIds.set(env, LINKS.map((name) => {
      const i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, name);
      if (i < 0) throw new Error(`model has no body ${name}`);
      return i;
    }));
  }
  return bodyIds.get(env);
}

export function armPoints(env) {
  const x = env.data.xpos;
  return ids(env).map((i) => [x[3 * i], x[3 * i + 1], x[3 * i + 2]]);
}

export function cubeState(env) {
  const q = env.obs().cube_pose;
  return { position: q.slice(0, 3), quaternion: [q[4], q[5], q[6], q[3]] };
}

export function createView(THREE, canvas, cubeHalf) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf2f2f2);
  scene.add(new THREE.AmbientLight(0xffffff, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  sun.position.set(0.5, -0.8, 1.2);
  scene.add(sun);
  const table = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshStandardMaterial({ color: 0xc9c2b4 }));
  scene.add(table);
  const cube = new THREE.Mesh(new THREE.BoxGeometry(2 * cubeHalf, 2 * cubeHalf, 2 * cubeHalf), new THREE.MeshStandardMaterial({ color: 0xd9531e }));
  scene.add(cube);
  const links = LINKS.slice(1).map(() => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 1, 12), new THREE.MeshStandardMaterial({ color: 0x2f5d8a }));
    scene.add(m);
    return m;
  });
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
  camera.up.set(0, 0, 1);
  camera.position.set(0.55, -0.55, 0.45);
  camera.lookAt(0.15, 0, 0.1);

  const up = new THREE.Vector3(0, 1, 0), a = new THREE.Vector3(), b = new THREE.Vector3();
  function draw(env) {
    const pts = armPoints(env);
    links.forEach((m, i) => {
      a.set(...pts[i]); b.set(...pts[i + 1]);
      const len = a.distanceTo(b);
      m.visible = len > 1e-6;
      m.position.copy(a).add(b).multiplyScalar(0.5);
      m.scale.set(1, Math.max(len, 1e-6), 1);
      m.quaternion.setFromUnitVectors(up, b.clone().sub(a).normalize());
    });
    const c = cubeState(env);
    cube.position.set(...c.position);
    cube.quaternion.set(...c.quaternion);
    renderer.render(scene, camera);
  }
  function resize(width, height) {
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  return { draw, resize };
}
