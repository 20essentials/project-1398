import * as t3 from '@typegpu/three';
import * as THREE from 'three/webgpu';
import { d, std } from 'typegpu';
import { triNoise3D } from './triNoise.ts';

export type Vertex = {
  id: number;
  position: THREE.Vector3;
  isFixed: boolean;
  springIds: number[];
};

export type Spring = {
  id: number;
  vertex0: Vertex;
  vertex1: Vertex;
};

export const clothWidth = 1;
export const clothHeight = 1;
export const clothNumSegmentsX = 30;
export const clothNumSegmentsY = 30;

interface VerletSimulationOptions {
  sphereRadius: number;
  sphereUniform: t3.TSLAccessor<d.F32, THREE.UniformNode<number>>;
  spherePositionUniform: t3.TSLAccessor<d.Vec3f, THREE.UniformNode<THREE.Vector3>>;
}

type TSLStorageAccessor<T extends d.AnyWgslData> = t3.TSLAccessor<T, THREE.StorageBufferNode>;

export class VerletSimulation {
  readonly vertices: Vertex[];
  readonly springs: Spring[];
  readonly vertexColumns: Vertex[][];

  readonly stiffnessUniform: t3.TSLAccessor<d.F32, THREE.UniformNode<number>>;
  readonly windUniform: t3.TSLAccessor<d.F32, THREE.UniformNode<number>>;
  readonly dampeningUniform: t3.TSLAccessor<d.F32, THREE.UniformNode<number>>;

  readonly vertexPositionBuffer: TSLStorageAccessor<d.WgslArray<d.Vec3f>>;
  readonly vertexForceBuffer: TSLStorageAccessor<d.WgslArray<d.Vec3f>>;
  readonly vertexParamsBuffer: TSLStorageAccessor<d.WgslArray<d.Vec3u>>;
  readonly springListBuffer: TSLStorageAccessor<d.WgslArray<d.U32>>;
  readonly springVertexIdBuffer: TSLStorageAccessor<d.WgslArray<d.Vec2u>>;
  readonly springRestLengthBuffer: TSLStorageAccessor<d.WgslArray<d.F32>>;
  readonly springForceBuffer: TSLStorageAccessor<d.WgslArray<d.Vec3f>>;

  readonly computeSpringForces: THREE.TSL.NodeObject<THREE.ComputeNode>;
  readonly computeVertexForces: THREE.TSL.NodeObject<THREE.ComputeNode>;

  constructor({ sphereRadius, sphereUniform, spherePositionUniform }: VerletSimulationOptions) {
    this.vertices = [];
    this.springs = [];
    this.vertexColumns = [];

    this.stiffnessUniform = t3.uniform(0.2, d.f32);
    this.windUniform = t3.uniform(1.0, d.f32);
    this.dampeningUniform = t3.uniform(0.99, d.f32);

    const addVerletVertex = (x: number, y: number, z: number, isFixed: boolean): Vertex => {
      const id = this.vertices.length;
      const vertex = {
        id,
        position: new THREE.Vector3(x, y, z),
        isFixed,
        springIds: [],
      };
      this.vertices.push(vertex);
      return vertex;
    };

    const addVerletSpring = (vertex0: Vertex, vertex1: Vertex) => {
      const id = this.springs.length;
      const spring = {
        id,
        vertex0,
        vertex1,
      };
      vertex0.springIds.push(id);
      vertex1.springIds.push(id);
      this.springs.push(spring);
      return spring;
    };

    for (let x = 0; x <= clothNumSegmentsX; x++) {
      const column = [];
      for (let y = 0; y <= clothNumSegmentsY; y++) {
        const posX = x * (clothWidth / clothNumSegmentsX) - clothWidth * 0.5;
        const posZ = y * (clothHeight / clothNumSegmentsY);
        const isFixed = y === 0 && x % 5 === 0;
        const vertex = addVerletVertex(posX, clothHeight * 0.5, posZ, isFixed);
        column.push(vertex);
      }

      this.vertexColumns.push(column);
    }

    for (let x = 0; x <= clothNumSegmentsX; x++) {
      for (let y = 0; y <= clothNumSegmentsY; y++) {
        const vertex0 = this.vertexColumns[x][y];
        if (x > 0) addVerletSpring(vertex0, this.vertexColumns[x - 1][y]);
        if (y > 0) addVerletSpring(vertex0, this.vertexColumns[x][y - 1]);
        if (x > 0 && y > 0) {
          addVerletSpring(vertex0, this.vertexColumns[x - 1][y - 1]);
        }
        if (x > 0 && y < clothNumSegmentsY) {
          addVerletSpring(vertex0, this.vertexColumns[x - 1][y + 1]);
        }
      }
    }

    const vertexCount = this.vertices.length;

    const springListArray = [];

    const vertexPositionArray = new Float32Array(vertexCount * 3);
    const vertexParamsArray = new Uint32Array(vertexCount * 3);

    for (let i = 0; i < vertexCount; i++) {
      const vertex = this.vertices[i];
      vertexPositionArray[i * 3] = vertex.position.x;
      vertexPositionArray[i * 3 + 1] = vertex.position.y;
      vertexPositionArray[i * 3 + 2] = vertex.position.z;
      vertexParamsArray[i * 3] = vertex.isFixed ? 1 : 0;
      if (!vertex.isFixed) {
        vertexParamsArray[i * 3 + 1] = vertex.springIds.length;
        vertexParamsArray[i * 3 + 2] = springListArray.length;
        springListArray.push(...vertex.springIds);
      }
    }

    this.vertexPositionBuffer = t3.instancedArray(vertexPositionArray, d.vec3f);
    this.vertexForceBuffer = t3.instancedArray(vertexCount, d.vec3f);
    this.vertexParamsBuffer = t3.instancedArray(vertexParamsArray, d.vec3u);

    this.springListBuffer = t3.instancedArray(new Uint32Array(springListArray), d.u32);
    this.springListBuffer.node.setPBO(true);

    const springCount = this.springs.length;

    const springVertexIdArray = new Uint32Array(springCount * 2);
    const springRestLengthArray = new Float32Array(springCount);

    for (let i = 0; i < springCount; i++) {
      const spring = this.springs[i];
      springVertexIdArray[i * 2] = spring.vertex0.id;
      springVertexIdArray[i * 2 + 1] = spring.vertex1.id;
      springRestLengthArray[i] = spring.vertex0.position.distanceTo(spring.vertex1.position);
    }

    this.springVertexIdBuffer = t3.instancedArray(springVertexIdArray, d.vec2u);
    this.springVertexIdBuffer.node.setPBO(true);

    this.springRestLengthBuffer = t3.instancedArray(springRestLengthArray, d.f32);

    this.springForceBuffer = t3.instancedArray(springCount * 3, d.vec3f);
    this.springForceBuffer.node.setPBO(true);

    this.computeSpringForces = t3
      .toTSL(() => {
        'use gpu';

        const idx = t3.instanceIndex.$;
        if (idx >= springCount) {
          return;
        }

        const vertexId = this.springVertexIdBuffer.$[idx];
        const restLength = this.springRestLengthBuffer.$[idx];

        const vertex0Position = this.vertexPositionBuffer.$[vertexId.x];
        const vertex1Position = this.vertexPositionBuffer.$[vertexId.y];

        const delta = std.sub(vertex1Position, vertex0Position);
        const dist = std.max(std.length(delta), 0.000001);
        const force = std.div((delta.mul(((dist - restLength) * this.stiffnessUniform.$ * 0.5))), dist);
        this.springForceBuffer.$[idx] = d.vec3f(force);
      })
      .compute(springCount);

    this.computeVertexForces = t3
      .toTSL(() => {
        'use gpu';
        const idx = t3.instanceIndex.$;

        if (idx >= vertexCount) {
          return;
        }

        const params = this.vertexParamsBuffer.$[idx];
        const isFixed = params.x;
        const springCount = params.y;
        const springPointer = params.z;

        if (isFixed === 1) {
          return;
        }

        const position = this.vertexPositionBuffer.$[idx];
        let force = d.vec3f(this.vertexForceBuffer.$[idx]);
        force = force.mul(this.dampeningUniform.$);

        const ptrStart = springPointer;
        const ptrEnd = ptrStart + springCount;
        for (let i = ptrStart; i < ptrEnd; i++) {
          const springId = this.springListBuffer.$[i];
          const springForce = this.springForceBuffer.$[springId];
          const springVertexIds = this.springVertexIdBuffer.$[springId];
          const factor = std.select(-1, 1, springVertexIds.x === idx);
          force = force.add(springForce.mul(d.f32(factor)));
        }

        force.y -= 0.00005;

        
        const time = t3.time.$;
        const noise = (triNoise3D(position, 1, time) - 0.2) * 0.0001;
        const windForce = noise * this.windUniform.$;
        force.z -= windForce;

        
        const deltaSphere = std.sub(position.add(force), spherePositionUniform.$);
        const dist = std.length(deltaSphere);
        force = force.add(deltaSphere.mul((std.max(0, sphereRadius - dist) / dist)).mul(sphereUniform.$));

        this.vertexForceBuffer.$[idx] = d.vec3f(force);
        this.vertexPositionBuffer.$[idx] = this.vertexPositionBuffer.$[idx].add(force);
      })
      .compute(vertexCount);
  }

  async update(renderer: THREE.WebGPURenderer) {
    await renderer.computeAsync(this.computeSpringForces);
    await renderer.computeAsync(this.computeVertexForces);
  }
}
