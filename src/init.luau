--!strict

local Matrix = require("@self/Matrix")

export type MatrixData = Matrix.MatrixData
export type Matrix = Matrix.Matrix
export type LUFactor = Matrix.LUFactor
export type CholeskyFactor = Matrix.CholeskyFactor
export type LUResult = Matrix.LUResult
export type QRResult = Matrix.QRResult
export type EighResult = Matrix.EighResult
export type SVDResult = Matrix.SVDResult
export type NormKind = Matrix.NormKind

return Matrix
