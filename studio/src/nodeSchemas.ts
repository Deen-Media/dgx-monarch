/** The driver's node schemas, as the catalog carries them: inputs, outputs and output nodes. */
export interface NodeSchema {
  input?: { required?: Record<string, unknown>; optional?: Record<string, unknown> };
  output?: unknown[];
  output_node?: boolean;
}
export type ObjectInfo = Record<string, NodeSchema>;

/** Every input the class declares, required and optional, with its raw schema. */
export function declaredInputs(
  info: ObjectInfo | undefined,
  type: string,
): Record<string, unknown> {
  const schema = info?.[type]?.input;
  return { ...(schema?.required ?? {}), ...(schema?.optional ?? {}) };
}

/** The types of a class's plain inputs, by name, and of its outputs, by slot. */
export function schemaTypes(info: ObjectInfo | undefined, type: string) {
  const inputs = Object.entries(declaredInputs(info, type)).flatMap(([name, spec]) =>
    Array.isArray(spec) && typeof spec[0] === 'string' ? [[name, spec[0]] as [string, string]] : [],
  );
  const outputs = info?.[type]?.output ?? [];
  return { inputTypes: new Map(inputs), outputTypes: outputs.map(String) };
}
