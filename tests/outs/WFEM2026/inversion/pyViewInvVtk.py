# state file generated using paraview version 5.13.1
import paraview
paraview.compatibility.major = 5
paraview.compatibility.minor = 13

#### import the simple module from the paraview
from paraview.simple import *
#### disable automatic camera reset on 'Show'
paraview.simple._DisableFirstRenderCameraReset()

# ----------------------------------------------------------------
# setup views used in the visualization
# ----------------------------------------------------------------

# get the material library
materialLibrary1 = GetMaterialLibrary()

# Create a new 'Render View'
renderView1 = CreateView('RenderView')
renderView1.ViewSize = [1288, 1103]
renderView1.AxesGrid = 'Grid Axes 3D Actor'
renderView1.OrientationAxesVisibility = 0
renderView1.CenterOfRotation = [0.0, -1024.0, 1024.0]
renderView1.UseToneMapping = 1
renderView1.Exposure = 2.0
renderView1.StereoType = 'Crystal Eyes'
renderView1.CameraPosition = [-3941.4879986572614, 6940.268564862095, -2880.346422140793]
renderView1.CameraFocalPoint = [478.067607750919, -799.1739503974428, 926.0549725076582]
renderView1.CameraViewUp = [0.19782922755630525, -0.33932315338296676, -0.9196322059947202]
renderView1.CameraFocalDisk = 1.0
renderView1.CameraParallelScale = 2508.277496609974
renderView1.LegendGrid = 'Legend Grid Actor'
renderView1.PolarGrid = 'Polar Grid Actor'
renderView1.BackEnd = 'OSPRay raycaster'
renderView1.OSPRayMaterialLibrary = materialLibrary1

SetActiveView(None)

# ----------------------------------------------------------------
# setup view layouts
# ----------------------------------------------------------------

# create new layout object 'Layout #1'
layout1 = CreateLayout(name='Layout #1')
layout1.AssignView(0, renderView1)
layout1.SetSize(1288, 1103)

# ----------------------------------------------------------------
# restore active view
SetActiveView(renderView1)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# setup the data processing pipelines
# ----------------------------------------------------------------

# create a new 'Legacy VTK Reader'
invGrid_mordenvtk = LegacyVTKReader(registrationName='invGrid_morden.vtk', FileNames=['E:\\code_jintai\\VFEM\\tests\\outs\\WFEM2026\\inversion\\invGrid_morden.vtk'])


# create a new 'Clip'
clipGround1 = Clip(registrationName='GroundBot', Input=invGrid_mordenvtk)
clipGround1.ClipType = 'Plane'
clipGround1.HyperTreeGridClipper = 'Plane'
clipGround1.Scalars = ['CELLS', 'cell_depth']
clipGround1.Value = 7.5
clipGround1.ClipType.Origin = [0.0, 0.0, 0.0]
clipGround1.ClipType.Normal = [0.0, 0.0, -1.0]

clipGround2 = Clip(registrationName='GroundLeft', Input=clipGround1)
clipGround2.ClipType = 'Plane'
clipGround2.HyperTreeGridClipper = 'Plane'
clipGround2.Scalars = ['CELLS', 'cell_depth']
clipGround2.Value = 7.5
clipGround2.ClipType.Origin = [-2000.0, 0.0, 0.0]
clipGround2.ClipType.Normal = [-1.0, 0.0, 0.0]


clipGround = Clip(registrationName='GroundRight', Input=clipGround2)
clipGround.ClipType = 'Plane'
clipGround.HyperTreeGridClipper = 'Plane'
clipGround.Scalars = ['CELLS', 'cell_depth']
clipGround.Value = 7.5
clipGround.ClipType.Origin = [2000.0, 0.0, 0.0]
clipGround.ClipType.Normal = [1.0, 0.0, 0.0]


areaBottom = Clip(registrationName='areaBottom', Input=invGrid_mordenvtk)
areaBottom.ClipType = 'Plane'
areaBottom.HyperTreeGridClipper = 'Plane'
areaBottom.Scalars = ['CELLS', 'cell_depth']
areaBottom.Value = 7.5
areaBottom.ClipType.Origin = [0.0, 0.0, 1000.0]
areaBottom.ClipType.Normal = [0.0, 0.0, -1.0] 

areaBottom2 = Clip(registrationName='areaBottom2', Input=areaBottom)
areaBottom2.ClipType = 'Plane'
areaBottom2.HyperTreeGridClipper = 'Plane'
areaBottom2.Scalars = ['CELLS', 'cell_depth']
areaBottom2.Value = 7.5
areaBottom2.ClipType.Origin = [0.0, 0.0, 1200.0]
areaBottom2.ClipType.Normal = [0.0, 0.0, 1.0] 

areaBottom3 = Clip(registrationName='areaBottom3', Input=areaBottom2)
areaBottom3.ClipType = 'Plane'
areaBottom3.HyperTreeGridClipper = 'Plane'
areaBottom3.Scalars = ['CELLS', 'cell_depth']
areaBottom3.Value = 7.5
areaBottom3.ClipType.Origin = [-2000.0, 0.0, 0.0]
areaBottom3.ClipType.Normal = [-1.0, 0.0, 0.0] 


areaBottom4 = Clip(registrationName='areaBottom4', Input=areaBottom3)
areaBottom4.ClipType = 'Plane'
areaBottom4.HyperTreeGridClipper = 'Plane'
areaBottom4.Scalars = ['CELLS', 'cell_depth']
areaBottom4.Value = 7.5
areaBottom4.ClipType.Origin = [2000.0, 0.0, 0.0]
areaBottom4.ClipType.Normal = [1.0, 0.0, 0.0] 

areaBottom5 = Clip(registrationName='areaBottom4', Input=areaBottom4)
areaBottom5.ClipType = 'Plane'
areaBottom5.HyperTreeGridClipper = 'Plane'
areaBottom5.Scalars = ['CELLS', 'cell_depth']
areaBottom5.Value = 7.5
areaBottom5.ClipType.Origin = [0.0, -2000.0, 0.0]
areaBottom5.ClipType.Normal = [0.0, -1.0, 0.0] 

areaBotFinal = Clip(registrationName='areaBotFinal', Input=areaBottom5)
areaBotFinal.ClipType = 'Plane'
areaBotFinal.HyperTreeGridClipper = 'Plane'
areaBotFinal.Scalars = ['CELLS', 'cell_depth']
areaBotFinal.Value = 7.5
areaBotFinal.ClipType.Origin = [0.0, 1000.0, 0.0]
areaBotFinal.ClipType.Normal = [0.0, 1.0, 0.0]

clip_negay_pre = Clip(registrationName='negaY', Input=clipGround)
clip_negay_pre.ClipType = 'Plane'
clip_negay_pre.HyperTreeGridClipper = 'Plane'
clip_negay_pre.Scalars = ['CELLS', 'cell_depth']
clip_negay_pre.Value = 7.5
clip_negay_pre.ClipType.Origin = [0.0, 0.0, 1000.0]
clip_negay_pre.ClipType.Normal = [0.0, 0.0, 1.0] # 把y大于0的单元裁剪掉

clip_negay_pre1 = Clip(registrationName='negaY1', Input=clip_negay_pre)
clip_negay_pre1.ClipType = 'Plane'
clip_negay_pre1.HyperTreeGridClipper = 'Plane'
clip_negay_pre1.Scalars = ['CELLS', 'cell_depth']
clip_negay_pre1.Value = 7.5
clip_negay_pre1.ClipType.Origin = [0.0, -2000.0, 0.0]
clip_negay_pre1.ClipType.Normal = [0.0, -1.0, 0.0] #

clip_negay = Clip(registrationName='negaY', Input=clip_negay_pre1)
clip_negay.ClipType = 'Plane'
clip_negay.HyperTreeGridClipper = 'Plane'
clip_negay.Scalars = ['CELLS', 'cell_depth']
clip_negay.Value = 7.5
clip_negay.ClipType.Origin = [0.0, 0.0, 0.0]
clip_negay.ClipType.Normal = [0.0, 1.0, 0.0] # 把y大于0的单元裁剪掉

anaTop = Clip(registrationName='anaTop', Input=invGrid_mordenvtk)
anaTop.ClipType = 'Plane'
anaTop.HyperTreeGridClipper = 'Plane'
anaTop.Scalars = ['CELLS', 'cell_depth']
anaTop.Value = 7.5
anaTop.ClipType.Origin = [0.0, 0.0, 512-128]
anaTop.ClipType.Normal = [0.0, 0.0, -1.0] # 把y大于0的单元裁剪掉

anaBot =Clip(registrationName='anaBot', Input=anaTop)
anaBot.ClipType = 'Plane'
anaBot.HyperTreeGridClipper = 'Plane'
anaBot.Scalars = ['CELLS', 'cell_depth']
anaBot.Value = 7.5
anaBot.ClipType.Origin = [0.0, 0.0, 512+128]
anaBot.ClipType.Normal = [0.0, 0.0, 1.0] # 把y大于0的单元裁剪掉

anaLeft = Clip(registrationName='anaLeft', Input=anaBot)
anaLeft.ClipType = 'Plane'
anaLeft.HyperTreeGridClipper = 'Plane'
anaLeft.Scalars = ['CELLS', 'cell_depth']
anaLeft.Value = 7.5
anaLeft.ClipType.Origin = [-512.0, 0.0, 0.0]
anaLeft.ClipType.Normal = [-1.0, 0.0, 0.0] # 把y大于0的单元裁剪掉

anaRight = Clip(registrationName='anaRight', Input=anaLeft)
anaRight.ClipType = 'Plane'
anaRight.HyperTreeGridClipper = 'Plane'
anaRight.Scalars = ['CELLS', 'cell_depth']
anaRight.Value = 7.5
anaRight.ClipType.Origin = [512.0, 0.0, 0.0]
anaRight.ClipType.Normal = [1.0, 0.0, 0.0] # 把y大于0的单元裁剪掉

anaFront = Clip(registrationName='anaFront', Input=anaRight)
anaFront.ClipType = 'Plane'
anaFront.HyperTreeGridClipper = 'Plane'
anaFront.Scalars = ['CELLS', 'cell_depth']
anaFront.Value = 7.5
anaFront.ClipType.Origin = [0.0, 512.0, 0.0]
anaFront.ClipType.Normal = [0.0, 1.0, 0.0] # 把y大于0的单元裁剪掉

anaFinal = Clip(registrationName='anaFinal', Input=anaFront)
anaFinal.ClipType = 'Plane'
anaFinal.HyperTreeGridClipper = 'Plane'
anaFinal.Scalars = ['CELLS', 'cell_depth']
anaFinal.Value = 7.5
anaFinal.ClipType.Origin = [0.0, -512.0, 0.0]
anaFinal.ClipType.Normal = [0.0, -1.0, 0.0] # 把y大于0的单元裁剪掉

# create a new 'Calculator'
calLnX_negay = Calculator(registrationName='calLnX_negay', Input=clip_negay)
calLnX_negay.AttributeType = 'Cell Data'
calLnX_negay.Function = 'log10(cell_EC)'

calLnX_ana = Calculator(registrationName='calLnX_ana', Input=anaFinal)
calLnX_ana.AttributeType = 'Cell Data'
calLnX_ana.Function = 'log10(cell_EC)'

calLnX_bot = Calculator(registrationName='calLnX_bot', Input=areaBotFinal)
calLnX_bot.AttributeType = 'Cell Data'
calLnX_bot.Function = 'log10(cell_EC)'

calLnX_negay_inv = Calculator(registrationName='calLnX_negay_inv', Input=clip_negay)
calLnX_negay_inv.AttributeType = 'Cell Data'
calLnX_negay_inv.Function = '"lg(X)014"'

calLnX_ana_inv = Calculator(registrationName='calLnX_ana', Input=anaFinal)
calLnX_ana_inv.AttributeType = 'Cell Data'
calLnX_ana_inv.Function = '"lg(X)014"'

calLnX_bot_inv = Calculator(registrationName='calLnX_bot', Input=areaBotFinal)
calLnX_bot_inv.AttributeType = 'Cell Data'
calLnX_bot_inv.Function = '"lg(X)014"'


# ----------------------------------------------------------------
# setup the visualization in view 'renderView1'
# ----------------------------------------------------------------
# get 2D transfer function for 'Result'
resultTF2D = GetTransferFunction2D('calLnX_negay_inv')
resultTF2D.ScalarRangeInitialized = 1
resultTF2D.Range = [-2.3, -1.7, 0.0, 1.0]

# get color transfer function/color map for 'Result'
resultLUT = GetColorTransferFunction('calLnX_negay_inv')
resultLUT.TransferFunction2D = resultTF2D
resultLUT.RGBPoints = [-2.166051647731258, 0.231373, 0.298039, 0.752941, -1.9782535014919709, 0.865003, 0.865003, 0.865003, -1.7904553552526838, 0.705882, 0.0156863, 0.14902]
resultLUT.ScalarRangeInitialized = 1.0

# get opacity transfer function/opacity map for 'calLnX_negay'
resultPWF = GetOpacityTransferFunction('calLnX_negay_inv')
resultPWF.Points = [-2.166051647731258, 0.0, 0.5, 0.0, -1.7904553552526838, 1.0, 0.5, 0.0]
resultPWF.ScalarRangeInitialized = 1

# show data from cal_lnX
for showVar in [calLnX_negay_inv, calLnX_ana_inv, calLnX_bot_inv, calLnX_negay, calLnX_ana, calLnX_bot]:
    calculator2Display = Show(showVar, renderView1, 'UnstructuredGridRepresentation')
    # trace defaults for the display properties.
    calculator2Display.Representation = 'Surface With Edges'
    calculator2Display.ColorArrayName = ['CELLS', 'Result']
    calculator2Display.LookupTable = resultLUT
    calculator2Display.PointSize = 1.0
    calculator2Display.LineWidth = 0.1
    calculator2Display.SelectNormalArray = 'None'
    calculator2Display.SelectTangentArray = 'None'
    calculator2Display.SelectTCoordArray = 'None'
    calculator2Display.TextureTransform = 'Transform2'
    calculator2Display.EdgeOpacity = 0.75
    calculator2Display.BackfaceRepresentation = 'Surface With Edges'
    calculator2Display.Pickable = 0
    calculator2Display.NonlinearSubdivisionLevel = 2
    calculator2Display.OSPRayScaleFunction = 'Piecewise Function'
    calculator2Display.Assembly = ''
    calculator2Display.SelectedBlockSelectors = ['']
    calculator2Display.SelectOrientationVectors = 'None'
    calculator2Display.ScaleFactor = 409.6
    calculator2Display.SelectScaleArray = 'Result'
    calculator2Display.GlyphType = 'Arrow'
    calculator2Display.GlyphTableIndexArray = 'Result'
    calculator2Display.GaussianRadius = 20.48
    calculator2Display.SetScaleArray = [None, '']
    calculator2Display.ScaleTransferFunction = 'Piecewise Function'
    calculator2Display.OpacityArray = [None, '']
    calculator2Display.OpacityTransferFunction = 'Piecewise Function'
    calculator2Display.DataAxesGrid = 'Grid Axes Representation'
    calculator2Display.PolarAxes = 'Polar Axes Representation'
    calculator2Display.ScalarOpacityFunction = resultPWF
    calculator2Display.ScalarOpacityUnitDistance = 130.31659262868823
    calculator2Display.OpacityArrayName = ['CELLS', 'Result']
    calculator2Display.SelectInputVectors = [None, '']
    calculator2Display.WriteLog = ''
    # show color legend
    calculator2Display.SetScalarBarVisibility(renderView1, True)
# setup the color legend parameters for each legend in this view

# get color legend/bar for resultLUT in view renderView1
resultLUTColorBar = GetScalarBar(resultLUT, renderView1)
resultLUTColorBar.WindowLocation = 'Any Location'
resultLUTColorBar.Position = [0.811614906832298, 0.5049864007252947]
resultLUTColorBar.Title = 'lg($\\sigma$)'
resultLUTColorBar.ComponentTitle = ''
resultLUTColorBar.ScalarBarLength = 0.32999999999999996
resultLUTColorBar.TitleColor = [0.0, 0.0, 0.0]
resultLUTColorBar.TitleFontFamily = 'Times'
resultLUTColorBar.TitleFontSize = 40
resultLUTColorBar.LabelColor = [0.0, 0.0, 0.0]
resultLUTColorBar.LabelFontFamily = 'Times'
resultLUTColorBar.LabelFontSize = 40
resultLUTColorBar.ScalarBarThickness = 30
resultLUTColorBar.ScalarBarLength = 0.3300000000000006
resultLUTColorBar.RangeLabelFormat = '%-#3.1f'

# set color bar visibility
resultLUTColorBar.Visibility = 1



# ----------------------------------------------------------------
# setup color maps and opacity maps used in the visualization
# note: the Get..() functions create a new object, if needed
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# setup animation scene, tracks and keyframes
# note: the Get..() functions create a new object, if needed
# ----------------------------------------------------------------

# get the time-keeper
timeKeeper1 = GetTimeKeeper()

# initialize the timekeeper

# get time animation track
timeAnimationCue1 = GetTimeTrack()

# initialize the animation track

# get animation scene
animationScene1 = GetAnimationScene()

# initialize the animation scene
animationScene1.ViewModules = renderView1
animationScene1.Cues = timeAnimationCue1
animationScene1.AnimationTime = 0.0

# initialize the animation scene

# ----------------------------------------------------------------
# restore active source
SetActiveSource(calLnX_negay)
# ----------------------------------------------------------------


##--------------------------------------------
## You may need to add some code at the end of this python script depending on your usage, eg:
#
## Render all views to see them appears
RenderAllViews()
#
## Interact with the view, usefull when running from pvpython
Interact()
#
## Save a screenshot of the active view
# SaveScreenshot("path/to/screenshot.png")
#
## Save a screenshot of a layout (multiple splitted view)
# SaveScreenshot("path/to/screenshot.png", GetLayout())
#
## Save all "Extractors" from the pipeline browser
# SaveExtracts()
#
## Save a animation of the current active view
# SaveAnimation()
#
## Please refer to the documentation of paraview.simple
## https://www.paraview.org/paraview-docs/latest/python/paraview.simple.html
##--------------------------------------------